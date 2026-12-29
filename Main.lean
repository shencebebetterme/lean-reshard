import Reshard

open Lean Reshard Reshard.Wire

private def usage : String := String.intercalate "\n" [
  "reshard plan LAYOUT.json                 generate a checked rank-local plan",
  "reshard check PLAN.json                  validate a captured or generated plan",
  "reshard locate PLAN.json I J ...         explain a global cell",
  "reshard replay PLAN.json VALUES.json     replay dense integer buffers",
  "reshard emit-lean PLAN.json              emit a kernel-checkable certificate",
  "reshard batch plan|check                 one JSON object per line on stdin",
  "Use - instead of a file to read stdin. Exit 0 accepted, 1 rejected, 2 input error."]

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

private def run : List String → IO UInt32
  | ["--help"] => do IO.println usage; return 0
  | ["batch", cmd] => do
    unless cmd == "plan" || cmd == "check" do return ← invalid usage
    batch cmd
  | cmd :: path :: args => do
    unless (["plan", "check", "emit-lean"].contains cmd && args.isEmpty) ||
        (cmd == "replay" && args.length == 1) || cmd == "locate" do
      return ← invalid usage
    process cmd (← readText path) args
  | _ => invalid usage

def main (args : List String) : IO UInt32 := do
  try run args
  catch e => invalid (toString e)
