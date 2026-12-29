import Reshard.Json

/-! Small accepted traces can be replayed as standalone kernel-checked Lean source.
All user-controlled content is rendered as natural-number literals. -/
namespace Reshard.Wire

variable {n : Nat}

private def listLit (xs : List String) := "[" ++ String.intercalate ", " xs ++ "]"

private def pointLit (v : Point n) := "#v" ++ listLit (v.toList.map toString)

private def indexLit (k : Index n) :=
  s!"⟨tensorName, {pointLit k.offset}, {k.index}⟩"

private def chunkLit (c : Chunk n) :=
  s!"⟨{indexLit c.key}, {pointLit c.sizes}⟩"

private def itemLit (r : Item n) :=
  s!"⟨{indexLit r.storage_index}, {indexLit r.dest_index}, {pointLit r.storage_offsets}, " ++
    s!"{pointLit r.dest_offsets}, {pointLit r.lengths}⟩"

private def rankLit (r : Rank n) :=
  s!"⟨{listLit (r.chunks.map chunkLit)}, {listLit (r.items.map itemLit)}⟩"

/-- For accepted plans, every emitted index has the single tensor name assigned by decoding. -/
def certificate (t : Trace n) : Except String String := do
  if n > 4 || t.fqn.length > 128 || t.ranks.length > 16 ||
      t.saved.length + (targets t.ranks).length > 16 || (reads t.ranks).length > 32 ||
      gridWork t.shape t.saved + gridWork t.shape (targets t.ranks) > 5000 then
    throw "kernel certificate exceeds the small-trace budget"
  unless (reads t.ranks).all (fun i => i.storage_index.fqn == t.fqn && i.dest_index.fqn == t.fqn) do
    throw "expected one tensor name"
  let codes := listLit (t.fqn.toList.map fun c => toString c.toNat)
  return String.intercalate "\n" [
    "import Reshard",
    "",
    "open Reshard",
    "namespace Capture",
    "set_option maxHeartbeats 4000000",
    "set_option maxRecDepth 8192",
    "",
    s!"def tensorName := String.ofList ({codes}.map Char.ofNat)",
    s!"def shape : Point {n} := {pointLit t.shape}",
    s!"def saved : List (Chunk {n}) := {listLit (t.saved.map chunkLit)}",
    s!"def ranks : List (Rank {n}) := {listLit (t.ranks.map rankLit)}",
    "",
    "theorem accepted : checkRanks shape saved ranks = true := by decide +kernel",
    "",
    "theorem valid : Valid shape saved (targets ranks) (reads ranks) :=",
    "  checkRanks_valid accepted",
    "",
    "theorem recovered {α : Type} {source : Buffers " ++ toString n ++ " α} {tensor : Point " ++ toString n ++ " → α}",
    s!"    (hs : Represents saved source tensor) (initial : Buffers {n} α)",
    s!"    (r : Rank {n}) (hr : r ∈ ranks) :",
    "    Represents r.chunks (execute r.items source initial) tensor :=",
    "  checkRanks_local_reassembles accepted hs initial r hr",
    "",
    "#print axioms accepted",
    "#print axioms recovered",
    "end Capture", ""]

end Reshard.Wire
