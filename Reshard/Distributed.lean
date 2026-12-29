import Reshard.Execute

/-!
DCP creates a load plan separately on each rank. A destination index hint
is local to one chunk list, so every destination rank may have index 0.
The tensor name and global offset distinguish their chunks. Per-rank checks
also reject a correct geometric copy delivered to the wrong rank.
-/
namespace Reshard

structure Rank (n : Nat) where
  chunks : List (Chunk n)
  items : List (Item n)
  deriving DecidableEq, Repr

variable {n : Nat}

def targets (ranks : List (Rank n)) := ranks.flatMap Rank.chunks

def reads (ranks : List (Rank n)) := ranks.flatMap Rank.items

def planRanks (saved : List (Chunk n)) (destinations : List (List (Chunk n))) : List (Rank n) :=
  destinations.map fun ds => ⟨ds, plan saved ds⟩

def checkRanks (shape : Point n) (saved : List (Chunk n)) (ranks : List (Rank n)) : Bool :=
  layoutOK shape saved && layoutOK shape (targets ranks) &&
    ranks.all fun r => decide (r.items.Perm (plan saved r.chunks))

theorem checkRanks_iff (shape : Point n) (saved : List (Chunk n)) (ranks : List (Rank n)) :
    checkRanks shape saved ranks = true ↔
      Partition shape saved ∧ Partition shape (targets ranks) ∧
      ∀ r ∈ ranks, r.items.Perm (plan saved r.chunks) := by
  simp [checkRanks, layoutOK_iff, List.all_eq_true, and_assoc]

/-- Completeness of the planner on well-formed input layouts. -/
theorem planRanks_checked {shape : Point n} {saved : List (Chunk n)}
    {destinations : List (List (Chunk n))}
    (hs : Partition shape saved) (hd : Partition shape destinations.flatten) :
    checkRanks shape saved (planRanks saved destinations) = true := by
  apply (checkRanks_iff _ _ _).mpr
  refine ⟨hs, ?_, ?_⟩
  · simpa [targets, planRanks, List.flatMap_map] using hd
  · intro r hr
    obtain ⟨ds, _, rfl⟩ := List.mem_map.mp hr
    exact List.Perm.refl _

private theorem combined_perm {saved : List (Chunk n)} {ranks : List (Rank n)}
    (localPlans : ∀ r ∈ ranks, r.items.Perm (plan saved r.chunks)) :
    (reads ranks).Perm (plan saved (targets ranks)) := by
  induction ranks with
  | nil => exact List.Perm.refl []
  | cons r rs ih =>
    have first := localPlans r (by simp)
    have rest := ih (fun a ha => localPlans a (List.mem_cons_of_mem _ ha))
    simpa [reads, plan, targets, List.flatMap_append] using first.append rest

variable {shape : Point n} {saved : List (Chunk n)} {ranks : List (Rank n)}

/-- A successful distributed check validates the full tensor, including inter-rank coverage. -/
theorem checkRanks_valid (ok : checkRanks shape saved ranks = true) :
    Valid shape saved (targets ranks) (reads ranks) := by
  obtain ⟨hs, hd, hr⟩ := (checkRanks_iff _ _ _).mp ok
  exact ⟨hs, hd, combined_perm hr⟩

theorem checkRanks_reassembles {α : Type} (ok : checkRanks shape saved ranks = true)
    {source : Buffers n α} {tensor : Point n → α}
    (hs : Represents saved source tensor) (initial : Buffers n α) :
    Represents (targets ranks) (execute (reads ranks) source initial) tensor :=
  (checkRanks_valid ok).reassembles hs initial

/-- Each rank needs only its own reads to recover every cell assigned to it. -/
theorem checkRanks_local_reassembles {α : Type} (ok : checkRanks shape saved ranks = true)
    {source : Buffers n α} {tensor : Point n → α}
    (hs : Represents saved source tensor) (initial : Buffers n α)
    (r : Rank n) (hr : r ∈ ranks) :
    Represents r.chunks (execute r.items source initial) tensor := by
  intro d hd q hq
  have v := checkRanks_valid ok
  have dm : d ∈ targets ranks := List.mem_flatMap.mpr ⟨r, hr, hd⟩
  have dh := target_covers hq
  have hp := Chunk.inside (v.destinations.fits _ dm) dh
  let p := add d.key.offset q
  have incl : r.items.Sublist (reads ranks) := by
    unfold reads
    rw [List.flatMap_def]
    exact List.sublist_flatten_of_mem (List.mem_map.mpr ⟨r, hr, rfl⟩)
  have sub : (writing r.items p).Sublist (writing (reads ranks) p) :=
    incl.filter (fun x : Item n => decide (x.Writes p))
  obtain ⟨s, _, sm, sh⟩ := v.sources.owner hp
  have localPerm := ((checkRanks_iff _ _ _).mp ok).2.2 r hr
  have copy : intersection s d ∈ r.items := localPerm.mem_iff.mpr
    (mem_plan.mpr ⟨d, hd, s, sm, covers_overlap sh dh, rfl⟩)
  have hit : intersection s d ∈ writing r.items p := List.mem_filter.mpr
    ⟨copy, decide_eq_true ((intersection_writes_iff s d p).mpr ⟨sh, dh⟩)⟩
  obtain ⟨_, hsingle, _⟩ := v.exactly_once hp
  have eq := sub.eq_of_length_le (by
    rw [hsingle]
    exact List.length_pos_of_mem hit)
  rw [execute_eq_of_writing_eq (k := d.key) (q := q) source initial eq]
  exact v.reassembles hs initial d dm q hq

end Reshard
