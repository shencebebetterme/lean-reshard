import Reshard.Json

/-! Human-readable counterexamples and coordinate queries for the typed checker. -/
namespace Reshard.Wire

open Lean
variable {n : Nat}

def reject (reason : String) (details : List (String × Json)) : Json :=
  Json.mkObj ([("valid", toJson false), ("reason", toJson reason)] ++ details)

def summary (t : Trace n) : Json :=
  Json.mkObj [("valid", toJson true), ("fqn", toJson t.fqn), ("size", pointJson t.shape),
    ("elements", toJson t.shape.toList.prod), ("saved_chunks", toJson t.saved.length),
    ("target_chunks", toJson (targets t.ranks).length), ("ranks", toJson t.ranks.length),
    ("reads", toJson (reads t.ranks).length)]

private def layoutError (name : String) (shape : Point n) (cs : List (Chunk n)) : Option Json := do
  if let some c := cs.find? (fun c => decide (¬ c.Fits shape)) then
    return reject "invalid_chunk" [("layout", toJson name), ("chunk", chunkJson c)]
  let p ← badCell? shape cs
  let hits := owners cs p
  return reject (if hits.isEmpty then "gap" else "overlap")
    [("layout", toJson name), ("point", pointJson p), ("multiplicity", toJson hits.length),
     ("owners", toJson (hits.map (fun c => indexJson c.key)))]

private def difference (xs ys : List (Item n)) : Option Json :=
  (ys.foldl List.erase xs).head?.map itemJson

/-- Diagnostic details are separate from the Boolean decision. -/
def explain (t : Trace n) : Json := Id.run do
  if let some e := layoutError "saved" t.shape t.saved then return e
  if let some e := layoutError "target" t.shape (targets t.ranks) then return e
  for (r, idx) in t.ranks.zipIdx do
    let expected := plan t.saved r.chunks
    if ¬ r.items.Perm expected then
      let missing := difference expected r.items
      let extra := difference r.items expected
      let reason := if missing.isNone then "extra_read"
        else if extra.isNone then "missing_read" else "changed_read"
      return reject reason [("rank", toJson idx), ("missing", toJson missing),
        ("unexpected", toJson extra)]
  return reject "rejected" []

/-- Query a checked plan by global cell, preserving per-rank destination indices. -/
def locate (t : Trace n) (p : Point n) : Except String Json := do
  unless Inside t.shape p do throw "point lies outside the tensor"
  for (r, idx) in t.ranks.zipIdx do
    if let [w] := writing r.items p then
      return Json.mkObj [("valid", toJson true), ("point", pointJson p), ("rank", toJson idx),
        ("storage_index", indexJson w.storage_index), ("storage_local", pointJson (w.sourceAt p)),
        ("dest_index", indexJson w.dest_index), ("dest_local", pointJson (w.destAt p))]
  throw "no unique writer"

end Reshard.Wire
