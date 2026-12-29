import Reshard.Dense

/-! The Hub index and DCP reader have separate ways to discover tensor locations.
Compare every (tensor name, shard file) association, including omitted tensors. -/
namespace Reshard.Dense

abbrev Routes := List (String × String)

def matchIndex (index physical : Routes) : Bool :=
  decide ((index.map Prod.fst).Nodup ∧ index.Perm physical)

theorem matchIndex_iff {index physical : Routes} :
    matchIndex index physical = true ↔ (index.map Prod.fst).Nodup ∧ index.Perm physical :=
  by simp [matchIndex]

private theorem unique_file {routes : Routes} {name a b : String}
    (unique : (routes.map Prod.fst).Nodup) (ha : (name, a) ∈ routes)
    (hb : (name, b) ∈ routes) : a = b := by
  induction routes with
  | nil => contradiction
  | cons x xs ih =>
    rw [List.map_cons, List.nodup_cons] at unique
    rcases List.mem_cons.mp ha with rfl | ta <;>
      rcases List.mem_cons.mp hb with h | tb
    · exact (congrArg Prod.snd h).symm
    · exact False.elim (unique.1 (List.mem_map.mpr ⟨(name, b), tb, rfl⟩))
    · subst x
      exact False.elim (unique.1 (List.mem_map.mpr ⟨(name, a), ta, rfl⟩))
    · exact ih unique.2 ta tb

/-- Every observed physical location must agree with the exact unique shard
named in the index, even if the loader itself ignored that index. -/
theorem verified_file {n : Nat} {src : Source n} {placement : Placement n}
    {world : Nat} {samples : List (Sample n)} {index physical : Routes}
    (route : matchIndex index physical = true)
    (present : (src.name, src.file) ∈ physical)
    (ok : verify src placement world samples = true)
    {s : Sample n} (hs : s ∈ samples) :
    (src.name, s.file) ∈ index ∧ (∀ f, (src.name, f) ∈ index → f = s.file) := by
  obtain ⟨unique, perm⟩ := matchIndex_iff.mp route
  rw [(verify_route ok hs).1]
  exact ⟨perm.mem_iff.mpr present,
    fun _ hf => unique_file unique hf (perm.mem_iff.mpr present)⟩

/-- Half-open offsets in a shard must tile its data section without gaps. -/
def packed (limit : Nat) : Nat → List (Nat × Nat) → Bool
  | base, [] => base == limit
  | base, (a, b) :: rest => base == a && decide (a < b) && packed limit b rest

def ownersAt (spans : List (Nat × Nat)) (p : Nat) :=
  spans.filter fun span => decide (span.1 ≤ p ∧ p < span.2)

/-- The native file-layout check accounts for each payload byte exactly once,
and assigns no tensor to an index inside the header or past the end. -/
theorem packed_cover {limit base : Nat} {spans : List (Nat × Nat)}
    (h : packed limit base spans = true) (p : Nat) :
    base ≤ limit ∧ (ownersAt spans p).length = if base ≤ p ∧ p < limit then 1 else 0 := by
  induction spans generalizing base with
  | nil =>
    simp [packed] at h
    subst base
    simp [ownersAt]
  | cons pair rest ih =>
    obtain ⟨a, b⟩ := pair
    simp only [packed, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, lt⟩, good⟩ := h
    obtain ⟨le, tailCount⟩ := ih good
    refine ⟨by omega, ?_⟩
    unfold ownersAt at *
    simp only [List.filter_cons, decide_eq_true_eq]
    split <;> simp only [List.length_cons, tailCount] <;> split <;> split <;> omega

end Reshard.Dense
