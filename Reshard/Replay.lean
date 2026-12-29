import Reshard.Report
import Reshard.RowMajor

/-! Execute the actual rank-local reads against a small, dense integer capture. -/
namespace Reshard.Wire

open Lean
variable {n : Nat}

private def lengths (label : String) (cs : List (Chunk n)) (rows : Array (Array Int)) :
    Except String Unit := do
  unless rows.size == cs.length do throw s!"{label} expected {cs.length} chunks"
  for c in cs, values in rows do
    unless c.sizes.toList.prod == values.size do
      throw s!"{label} expected {c.sizes.toList.prod} values in chunk at {c.key.offset.toList}"

private def storage (metadata : Array (Chunk n)) (rows : Array (Array Int)) :
    Buffers n (Option Int) := fun key q => do
  let c ← metadata[key.index]?
  guard (key = c.key)
  let row ← rows[key.index]?
  row[RowMajor.number c.sizes q]?

def replay (t : Trace n) (raw : String) : Except String Json := do
  if t.shape.toList.prod > 65536 ||
      t.shape.toList.prod * (reads t.ranks).length * (n + 1) > 50000000 then
    throw "value replay exceeds the CLI work budget"
  let j ← parse raw
  fields j ["saved_values", "target_values"]
  let saved ← j.getObjValAs? (Array (Array Int)) "saved_values"
  let target ← j.getObjValAs? (Array (Array Int)) "target_values"
  lengths "saved_values" t.saved saved
  lengths "target_values" (targets t.ranks) target
  let source := storage t.saved.toArray saved
  let mut idx := 0
  let mut checked := 0
  for (r, ordinal) in t.ranks.zipIdx do
    let output := execute r.items source (fun _ _ => none)
    for c in r.chunks do
      let some expected := target[idx]? | throw "missing target chunk"
      for i in [:expected.size] do
        let q := RowMajor.position c.sizes i
        let actual := output c.key q
        if actual != expected[i]? then
          return reject "value_mismatch" [("point", pointJson (add c.key.offset q)),
            ("rank", toJson ordinal), ("dest_local", pointJson q),
            ("expected", toJson expected[i]?), ("actual", toJson actual)]
        checked := checked + 1
      idx := idx + 1
  return (summary t).setObjVal! "values_checked" (toJson checked)

end Reshard.Wire
