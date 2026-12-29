import Reshard

open Lean Reshard Reshard.Wire

private def usage : String := String.intercalate "\n" [
  "reshard plan LAYOUT.json                 generate a checked rank-local plan",
  "reshard check PLAN.json                  validate a captured or generated plan",
  "reshard requests PLAN.json               check partial or replicated target buffers",
  "reshard restore TRACE.json INDEX.json    compare DCP observations with HF shard bytes",
  "reshard emit-restore TRACE INDEX FQN     emit proof with the full selected shard bytes",
  "reshard locate PLAN.json I J ...         explain a global cell",
  "reshard replay PLAN.json VALUES.json     replay dense integer buffers",
  "reshard emit-lean PLAN.json              emit a kernel-checkable certificate",
  "reshard batch plan|check                 one JSON object per line on stdin",
  "Use - for the JSON document on stdin. Index paths are local files. Exit 0 accepted, 1 rejected, 2 input error."]

private def invalid (msg : String) : IO UInt32 := do
  IO.println (reject "input" [("detail", toJson msg)]).compress
  return 2

private def answer (j : Json) : IO UInt32 := do
  IO.println j.compress
  return if j.getObjValD "valid" == Json.bool true then 0 else 1

private def readText (path : String) : IO String := do
  if path == "-" then (← IO.getStdin).readToEnd else IO.FS.readFile path

private def point (rank : Nat) (args : List String) : Except String (Point rank) := do
  let xs ← args.mapM fun arg => do
    if arg.length > 128 then throw "coordinate exceeds 128 digits"
    let some x := arg.toNat? | throw "expected natural coordinates"
    pure x
  vector rank xs.toArray

private def process (cmd raw : String) (args : List String) : IO UInt32 := do
  match decode (cmd == "plan") raw with
  | .error e => invalid e
  | .ok ⟨n, t⟩ =>
    if cmd == "requests" then
      let count := ((targets t.ranks).map (fun c => c.sizes.toList.prod)).sum
      unless checkRequests t.shape t.saved t.ranks do return ← answer (reject "invalid_requests" [])
      return ← answer ((summary t).setObjVal! "requested_values" (toJson count))
    unless checkRanks t.shape t.saved t.ranks do return ← answer (explain t)
    match cmd, args with
    | "plan", [] => do IO.println (encode t).compress; return 0
    | "check", [] => answer (summary t)
    | "locate", coords =>
      match (point n coords).bind (locate t) with
      | .ok result => answer result
      | .error e => invalid e
    | "replay", [values] =>
      match replay t (← readText values) with
      | .ok result => answer result
      | .error e => invalid e
    | "emit-lean", [] =>
      match certificate t with
      | .ok code => do IO.print code; return 0
      | .error e => invalid e
    | _, _ => invalid usage

private def batch (cmd : String) : IO UInt32 := do
  let input ← IO.getStdin
  let mut status := 0
  let mut seen := false
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    seen := true
    status := max status (← process cmd line [])
  if !seen then return ← invalid "empty batch"
  return status

private def restore (trace index : String) (selected : Option String) : IO UInt32 := do
  let path : System.FilePath := index
  let md ← path.symlinkMetadata
  unless md.type == .file && md.byteSize.toNat ≤ 8 * 1024 * 1024 do
    return ← invalid "expected a regular local index up to 8 MiB"
  let raw ← readText trace
  let indexRaw ← IO.FS.readFile path
  let files ← HF.loadShardFiles path
  match HF.restore raw indexRaw files with
  | .ok result =>
    if let some name := selected then
      unless result.getObjValD "valid" == Json.bool true do return ← answer result
      match HF.restoreCertificate raw indexRaw files name with
      | .ok code => do IO.print code; return 0
      | .error e => invalid e
    else answer result
  | .error e => invalid e

private def run : List String → IO UInt32
  | ["--help"] => do IO.println usage; return 0
  | ["restore", trace, index] => restore trace index none
  | ["emit-restore", trace, index, key] => restore trace index (some key)
  | ["batch", cmd] => do
    unless cmd == "plan" || cmd == "check" do return ← invalid usage
    batch cmd
  | cmd :: path :: args => do
    unless (["plan", "check", "requests", "emit-lean"].contains cmd && args.isEmpty) ||
        (cmd == "replay" && args.length == 1) || cmd == "locate" do
      return ← invalid usage
    process cmd (← readText path) args
  | _ => invalid usage

def main (args : List String) : IO UInt32 := do
  try run args
  catch e => invalid (toString e)
