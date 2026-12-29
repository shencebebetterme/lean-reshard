import Lean.Data.Json
import Reshard.Distributed

/-! A single-tensor JSON projection of DCP metadata and per-rank read items. -/
namespace Reshard.Wire

open Lean

structure Trace (n : Nat) where
  fqn : String
  shape : Point n
  saved : List (Chunk n)
  ranks : List (Rank n)

variable {n : Nat}

/- Lean's object parser inserts in a map. Compare the number of syntactic
members with the parsed tree so repeated (including escaped) keys cannot
silently replace earlier claims. Preflight also excludes JSON exponents. -/
private def members : Nat → Json → Nat
  | 0, _ => 0
  | k + 1, .obj fields => fields.size + fields.toList.foldl (fun t x => t + members k x.2) 0
  | k + 1, .arr xs => xs.foldl (fun t x => t + members k x) 0
  | _ + 1, _ => 0

def parse (raw : String) : Except String Json := do
  if raw.utf8ByteSize > 8 * 1024 * 1024 then throw "input exceeds 8 MiB"
  let mut quoted := false
  let mut escaped := false
  let mut count := 0
  let mut depth := 0
  let mut digits := 0
  for c in raw do
    if quoted then
      if escaped then escaped := false
      else if c == '\\' then escaped := true
      else if c == '"' then quoted := false
    else
      if c == '"' then quoted := true
      if c == ':' then count := count + 1
      if c == '[' || c == '{' then depth := depth + 1
      if c == ']' || c == '}' then depth := depth - 1
      if depth > 16 then throw "JSON nesting exceeds 16 levels"
      if c == '.' || c == 'e' || c == 'E' then throw "expected integer literals"
      digits := if c.isDigit then digits + 1 else 0
      if digits > 128 then throw "integer exceeds 128 digits"
  let j ← Json.parse raw
  if count != members 16 j then throw "duplicate JSON object key"
  return j

def fields (j : Json) (names : List String) : Except String Unit := do
  let keys := (← j.getObj?).keys
  unless keys.isPerm names do throw s!"expected exactly the fields {names}, got {keys}"

def vector (rank : Nat) (xs : Array Nat) : Except String (Point rank) :=
  if h : xs.size = rank then .ok (Vector.cast h xs.toVector)
  else .error s!"expected {rank} coordinates, got {xs.size}"

private def coordinates (rank : Nat) (j : Json) (name : String) : Except String (Point rank) := do
  vector rank (← j.getObjValAs? (Array Nat) name)

private def chunks (rank : Nat) (fqn : String) (j : Json) : Except String (List (Chunk rank)) := do
  (← j.getArr?).toList.mapIdxM fun idx c => do
    fields c ["offsets", "sizes"]
    return ⟨⟨fqn, ← coordinates rank c "offsets", idx⟩, ← coordinates rank c "sizes"⟩

private def readIndex (rank : Nat) (j : Json) : Except String (Index rank) := do
  fields j ["fqn", "offset", "index"]
  return ⟨← j.getObjValAs? String "fqn", ← coordinates rank j "offset", ← j.getObjValAs? Nat "index"⟩

private def readItem (rank : Nat) (j : Json) : Except String (Item rank) := do
  fields j ["type", "storage_index", "dest_index", "storage_offsets", "dest_offsets", "lengths"]
  unless (← j.getObjValAs? String "type") == "TENSOR" do throw "only TENSOR reads are supported"
  return ⟨← readIndex rank (← j.getObjVal? "storage_index"),
    ← readIndex rank (← j.getObjVal? "dest_index"),
    ← coordinates rank j "storage_offsets", ← coordinates rank j "dest_offsets",
    ← coordinates rank j "lengths"⟩

private def rankPlan (rank : Nat) (fqn : String) (generate : Bool) (j : Json) :
    Except String (Rank rank) := do
  fields j (if generate then ["chunks"] else ["chunks", "items"])
  let ds ← chunks rank fqn (← j.getObjVal? "chunks")
  let items ← if generate then pure [] else do
    (← (← j.getObjVal? "items").getArr?).toList.mapM (readItem rank)
  return ⟨ds, items⟩

/-- Estimate comparisons for the endpoint grid. No enumeration of actual tensor data. -/
def gridWork (shape : Point n) (cs : List (Chunk n)) : Nat :=
  let steps := ((List.finRange n).map fun i => (Grid.samples shape cs i).length).prod
  steps * (cs.length + 1) * (n + 1)

def decode (generate : Bool) (raw : String) : Except String (Σ n, Trace n) := do
  let j ← parse raw
  fields j ["version", "fqn", "size", "saved", "ranks"]
  unless (← j.getObjValAs? Nat "version") == 1 do throw "expected schema version 1"
  let fqn ← j.getObjValAs? String "fqn"
  if fqn.isEmpty || fqn.length > 1024 then throw "expected a 1–1024 character tensor name"
  let size ← j.getObjValAs? (Array Nat) "size"
  if size.size > 64 || size.contains 0 then throw "expected at most 64 positive extents"
  let shape := size.toVector
  let saved ← chunks size.size fqn (← j.getObjVal? "saved")
  let ranks ← (← (← j.getObjVal? "ranks").getArr?).toList.mapM (rankPlan size.size fqn generate)
  let ds := targets ranks
  if saved.length > 512 || ds.length > 512 || ranks.length > 512 then
    throw "limit of 512 saved chunks, target chunks and ranks"
  if saved.length * ds.length > 4096 || (reads ranks).length > 4096 then
    throw "limit of 4096 candidate pairs and reads"
  if gridWork shape saved + gridWork shape ds > 100000000 then
    throw "endpoint grid exceeds the CLI work budget"
  let final := if generate then planRanks saved (ranks.map Rank.chunks) else ranks
  return ⟨size.size, ⟨fqn, shape, saved, final⟩⟩

def pointJson (p : Point n) : Json := toJson p.toList

def indexJson (k : Index n) : Json := Json.mkObj
  [("fqn", toJson k.fqn), ("offset", pointJson k.offset), ("index", toJson k.index)]

def chunkJson (c : Chunk n) : Json := Json.mkObj
  [("offsets", pointJson c.key.offset), ("sizes", pointJson c.sizes)]

def itemJson (r : Item n) : Json := Json.mkObj
  [("type", "TENSOR"), ("storage_index", indexJson r.storage_index),
   ("dest_index", indexJson r.dest_index), ("storage_offsets", pointJson r.storage_offsets),
   ("dest_offsets", pointJson r.dest_offsets), ("lengths", pointJson r.lengths)]

def rankJson (r : Rank n) : Json := Json.mkObj
  [("chunks", toJson (r.chunks.map chunkJson)), ("items", toJson (r.items.map itemJson))]

def encode (t : Trace n) : Json := Json.mkObj
  [("version", toJson 1), ("fqn", toJson t.fqn), ("size", pointJson t.shape),
   ("saved", toJson (t.saved.map chunkJson)), ("ranks", toJson (t.ranks.map rankJson))]

end Reshard.Wire
