import Reshard.Json
import Reshard.Optimizer

open Lean Reshard.Optimizer
open Reshard.Wire (parse fields)

namespace Resume

private def nat (j : Json) (k : String) : Except String Nat := j.getObjValAs? Nat k

private def key (j : Json) (k : String) : Except String Key := do
  let s ← j.getObjValAs? String k
  unless 0 < s.length && s.length ≤ 256 do throw "expected a 1–256 character FQN"
  -- Lean's JSON parser replaces lone surrogate escapes with U+FFFD. Refuse
  -- the replacement character so distinct malformed names cannot coincide.
  if s.contains '\ufffd' then throw "invalid FQN: U+FFFD is reserved"
  return s.toList.map Char.toNat

private def metadata (j : Json) : Except String Metadata := do
  fields j ["name", "shape", "group", "options", "step"]
  let shape ← j.getObjValAs? (List Nat) "shape"
  if shape.length > 64 then throw "too many dimensions"
  let o ← j.getObjVal? "options"
  fields o ["lr", "beta1", "beta2", "eps", "decay"]
  let word := fun k => do
    let n ← nat o k
    unless n < 2^64 do throw "expected binary64 option words"
    pure n
  let step ← nat j "step"
  unless step < 2^24 do throw "step must support a unit increment in binary32"
  return ⟨← key j "name", shape, ← nat j "group",
    ⟨← word "lr", ← word "beta1", ← word "beta2", ← word "eps", ← word "decay"⟩, step⟩

private def rows {α : Type} (j : Json) (k : String) (limit : Nat)
    (f : Json → Except String α) : Except String (List α) := do
  let a ← (← j.getObjVal? k).getArr?
  if a.size > limit then throw s!"too many {k} (limit {limit})"
  a.toList.mapM f

private def cells (j : Json) : Except String (List Cell) :=
  rows j "cells" 65536 fun c => do
    let [w, m, v] ← fromJson? (α := List Nat) c | throw "expected [weight, first, second]"
    unless [w, m, v].all (· < 2^32) do throw "expected binary32 tensor words"
    return ⟨w, m, v⟩

def decode (raw : String) : Except String Reshard.Optimizer.Trace := do
  let j ← parse raw
  fields j ["profile", "world", "saved", "loaded"]
  unless (← j.getObjValAs? String "profile") == "adamw-f32-v1" do throw "unsupported profile"
  let ps ← rows j "saved" 256 fun p => do
    fields p ["info", "target", "cells"]
    let routes ← rows p "target" 512 fun r => do
      fields r ["rank", "offset", "count"]
      return (⟨← nat r "rank", ← nat r "offset", ← nat r "count"⟩ : Route)
    return (⟨← metadata (← p.getObjVal? "info"), routes, ← cells p⟩ : Parameter)
  let qs ← rows j "loaded" 256 fun q => do
    fields q ["info", "origin", "shards"]
    let shards ← rows q "shards" 512 fun s => do
      fields s ["rank", "offset", "cells"]
      return (⟨← nat s "rank", ← nat s "offset", ← cells s⟩ : Shard)
    return (⟨← metadata (← q.getObjVal? "info"), ← key q "origin", shards⟩ : Loaded)
  return ⟨← nat j "world", ps, qs⟩

private def fqn (k : Key) := String.ofList (k.map Char.ofNat)

def diagnosis (t : Reshard.Optimizer.Trace) : String := Id.run do
  if t.saved.isEmpty then return "empty optimizer"
  if ¬ (names t.saved).Nodup then return "duplicate saved parameter"
  if ¬ (names t.saved).Perm (names (t.loaded.map Loaded.assemble)) then
    return "loaded parameter names are not a permutation of saved names"
  if !supported t.saved then
    for p in t.saved do
      if !p.info.options.inDomain then return s!"{fqn p.info.name}: invalid AdamW options"
    return "saved group indices must start at 0 with no gaps"
  if !consistent t.saved then return "inconsistent options in a saved group"
  for q in t.loaded do
    let k := fqn q.info.name
    if q.origin ≠ q.info.name then return s!"{k}: optimizer state came from {fqn q.origin}"
    if !wellFormed t.world q then return s!"{k}: invalid shape, shard coverage or rank"
    let some p := lookup t.saved q.info.name | return s!"{k}: unknown parameter"
    if p.info.shape ≠ q.info.shape then return s!"{k}: shape mismatch"
    if p.info.group ≠ q.info.group then return s!"{k}: parameter group mismatch"
    if p.info.options ≠ q.info.options then return s!"{k}: group options mismatch"
    if p.info.step ≠ q.info.step then return s!"{k}: step mismatch"
    if p.target ≠ q.assemble.target then return s!"{k}: target mapping mismatch"
    for x in p.cells, y in q.assemble.cells, i in [:p.cells.length] do
      if x.weight ≠ y.weight then return s!"{k}[{i}]: weight mismatch"
      if x.first ≠ y.first then return s!"{k}[{i}]: exp_avg mismatch"
      if x.second ≠ y.second then return s!"{k}[{i}]: exp_avg_sq mismatch"
    if p.cells.length ≠ q.assemble.cells.length then return s!"{k}: length mismatch"
  return "invalid resume"

private def lit {α : Type} (xs : List α) (f : α → String) :=
  "[" ++ String.intercalate ", " (xs.map f) ++ "]"

private def infoLit (m : Metadata) :=
  let o := m.options
  s!"⟨{lit m.name toString}, {lit m.shape toString}, {m.group}, " ++
  s!"⟨{o.lr}, {o.beta1}, {o.beta2}, {o.eps}, {o.decay}⟩, {m.step}⟩"

private def cellLit (c : Cell) := s!"⟨{c.weight}, {c.first}, {c.second}⟩"

private def routeLit (r : Route) := s!"⟨{r.rank}, {r.offset}, {r.count}⟩"

private def shardLit (s : Shard) := s!"⟨{s.rank}, {s.offset}, {lit s.cells cellLit}⟩"

/-- Keep exact bytes in a line comment. Only hexadecimal digits can reach it.
The external verifier checks this binding and the numeric record independently. -/
private def inputHex (raw : String) : String :=
  raw.toUTF8.foldl (fun acc x =>
    (acc.push (Nat.digitChar (x.toNat / 16))).push (Nat.digitChar (x.toNat % 16))) ""

private def certificate (raw : String) (t : Reshard.Optimizer.Trace) : Except String String := do
  if raw.utf8ByteSize > 65536 then throw "certificate limit: 64 KiB of JSON"
  if t.saved.length > 8 || (t.saved.flatMap Parameter.cells).length > 64 ||
      t.saved.any (fun p => p.info.name.length > 64 || p.info.shape.length > 8) then
    throw "certificate limit: 8 parameters, 64 cells total, 64 characters per name and 8 axes"
  let ps := lit t.saved fun p =>
    s!"⟨{infoLit p.info}, {lit p.target routeLit}, {lit p.cells cellLit}⟩"
  let qs := lit t.loaded fun q =>
    s!"⟨{infoLit q.info}, {lit q.origin toString}, {lit q.shards shardLit}⟩"
  return String.intercalate "\n" [
    "import Reshard.Optimizer",
    s!"-- adamw-f32-v1 utf8-hex {inputHex raw}",
    "open Reshard.Optimizer",
    "namespace ResumeCapture",
    "set_option maxHeartbeats 4000000",
    "set_option maxRecDepth 8192",
    s!"def record : Trace := ⟨{t.world}, {ps}, {qs}⟩",
    "theorem accepted : check record = true := by decide +kernel",
    "theorem recovered : lookup (record.loaded.map Loaded.assemble) = lookup record.saved :=",
    "  by_name accepted",
    "theorem continued {C : Type} (a : Arithmetic) (g : C → Snapshot → Key → Nat → Nat) (x : C) :",
    "    advance a g x (lookup (record.loaded.map Loaded.assemble)) =",
    "    advance a g x (lookup record.saved) := next_step accepted a g x",
    "theorem reassembled {C : Type} (a : Arithmetic) (g : C → Snapshot → Key → Nat → Nat)",
    "    (x : C) :",
    "    lookup (record.loaded.map (fun q =>",
    "      (advanceLoaded a g x (lookup (record.loaded.map Loaded.assemble)) q).assemble)) =",
    "    advance a g x (lookup record.saved) := next_sharded accepted a g x",
    "#check next_assembled accepted",
    "#check local_cell accepted",
    "#check next_local accepted",
    "#print axioms accepted",
    "#print axioms continued",
    "#print axioms reassembled",
    "end ResumeCapture", ""]

private def failWith (msg : String) (code : UInt32 := 2) : IO UInt32 := do
  IO.println (Json.mkObj [("valid", toJson false), ("detail", toJson msg)]).compress
  return code

def run (args : List String) : IO UInt32 := do
  let usage := "resume check|emit-lean FILE.json|-"
  if args == ["--help"] then IO.println usage; return 0
  let [cmd, path] := args | return ← failWith usage
  unless cmd == "check" || cmd == "emit-lean" do return ← failWith usage
  let raw ← if path == "-" then (← IO.getStdin).readToEnd else IO.FS.readFile path
  let t ← match decode raw with
    | .ok t => pure t
    | .error msg => return ← failWith msg
  unless check t do return ← failWith (diagnosis t) 1
  if cmd == "emit-lean" then
    match certificate raw t with
    | .error msg => return ← failWith msg
    | .ok code => IO.print code
  else
    IO.println (Json.mkObj [("valid", toJson true), ("parameters", toJson t.saved.length),
      ("cells", toJson (t.saved.flatMap Parameter.cells).length)]).compress
  return 0

end Resume

def main (args : List String) : IO UInt32 := do
  try Resume.run args
  catch e =>
    IO.println (Json.mkObj [("valid", toJson false), ("detail", toJson (toString e))]).compress
    return 2
