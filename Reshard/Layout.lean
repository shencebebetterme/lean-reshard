import Reshard.Geometry

/-!
Exact layout validation by coordinate compression. An endpoint grid depends
on the chunk boundaries, not on the number of elements in the tensor.
A nonempty result of `badCell?` is a concrete gap or overlap witness.
-/
namespace Reshard

variable {n : Nat}

/-- Retain occurrences. Two identical chunks still count as two owners. -/
def owners (cs : List (Chunk n)) (p : Point n) : List (Chunk n) :=
  cs.filter fun c => decide (c.Covers p)

/-- Every chunk is well formed and each global cell has exactly one owner. -/
structure Partition (shape : Point n) (cs : List (Chunk n)) : Prop where
  fits : ∀ c ∈ cs, c.Fits shape
  unique : ∀ p, Inside shape p → (owners cs p).length = 1

theorem mem_owners {cs : List (Chunk n)} {c : Chunk n} {p : Point n} :
    c ∈ owners cs p ↔ c ∈ cs ∧ c.Covers p := by
  simp [owners]

theorem Partition.owner {shape : Point n} {cs : List (Chunk n)} (part : Partition shape cs)
    {p : Point n} (hp : Inside shape p) :
    ∃ c, owners cs p = [c] ∧ c ∈ cs ∧ c.Covers p := by
  obtain ⟨c, hc⟩ := List.length_eq_one_iff.mp (part.unique p hp)
  exact ⟨c, hc, mem_owners.mp (by simp [hc])⟩

theorem Partition.outside {shape : Point n} {cs : List (Chunk n)} (part : Partition shape cs)
    {p : Point n} (hp : ¬ Inside shape p) : owners cs p = [] := by
  apply List.filter_eq_nil_iff.mpr
  intro c hc hit
  exact hp (Chunk.inside (part.fits c hc) (of_decide_eq_true hit))

namespace Grid

def endpoints (cs : List (Chunk n)) (i : Fin n) : List Nat :=
  (0 :: cs.flatMap (fun c => [c.key.offset[i], c.stop i])).eraseDups

def samples (shape : Point n) (cs : List (Chunk n)) (i : Fin n) : List Nat :=
  (endpoints cs i).filter fun x => decide (x < shape[i])

private theorem zero_endpoint (cs : List (Chunk n)) (i : Fin n) :
    0 ∈ endpoints cs i := by simp [endpoints]

private theorem ends {cs : List (Chunk n)} {c : Chunk n} (hc : c ∈ cs) (i : Fin n) :
    c.key.offset[i] ∈ endpoints cs i ∧ c.stop i ∈ endpoints cs i := by
  constructor <;> apply List.mem_eraseDups.mpr <;> apply List.mem_cons_of_mem <;>
    exact List.mem_flatMap.mpr ⟨c, hc, by simp⟩

/-- Greatest endpoint at or before the coordinate. -/
private def floorAt (cs : List (Chunk n)) (i : Fin n) (x : Nat) : Nat :=
  ((endpoints cs i).filter fun a => decide (a ≤ x)).max (by
    have h : 0 ∈ ((endpoints cs i).filter fun a => decide (a ≤ x)) :=
      List.mem_filter.mpr ⟨zero_endpoint cs i, by simp⟩
    exact List.ne_nil_of_mem h)

private theorem floor_spec (cs : List (Chunk n)) (i : Fin n) (x : Nat) :
    floorAt cs i x ∈ endpoints cs i ∧ floorAt cs i x ≤ x ∧
      ∀ a ∈ endpoints cs i, a ≤ x → a ≤ floorAt cs i x := by
  unfold floorAt
  have h := List.mem_filter.mp (List.max_mem
    (l := (endpoints cs i).filter fun a => decide (a ≤ x))
    (List.ne_nil_of_mem (a := 0) (List.mem_filter.mpr ⟨zero_endpoint cs i, by simp⟩)))
  exact ⟨h.1, of_decide_eq_true h.2, fun _ ha le =>
    List.le_max_of_mem (List.mem_filter.mpr ⟨ha, decide_eq_true le⟩)⟩

def representative (cs : List (Chunk n)) (p : Point n) : Point n :=
  Vector.ofFn fun i => floorAt cs i p[i]

theorem representative_mem {shape p : Point n} (cs : List (Chunk n)) (hp : Inside shape p)
    (i : Fin n) : (representative cs p)[i] ∈ samples shape cs i := by
  have h := floor_spec cs i p[i]
  apply List.mem_filter.mpr
  have hrep : (representative cs p)[i] = floorAt cs i p[i] := by simp [representative]
  rw [hrep]
  exact ⟨h.1, decide_eq_true (Nat.lt_of_le_of_lt h.2.1 (hp i))⟩

/-- When rounding down to the endpoint grid no chunk gains or loses the point. -/
theorem representative_owners (cs : List (Chunk n)) (p : Point n) :
    owners cs (representative cs p) = owners cs p := by
  apply List.filter_congr
  intro c hc
  have same : c.Covers (representative cs p) ↔ c.Covers p := by
    constructor
    · intro h i
      specialize h i
      have hr : (representative cs p)[i] = floorAt cs i p[i] := by simp [representative]
      rw [hr] at h
      obtain ⟨_, hle, hmax⟩ := floor_spec cs i p[i]
      specialize hmax (c.stop i) (ends hc i).2
      omega
    · intro h i
      have hr : (representative cs p)[i] = floorAt cs i p[i] := by simp [representative]
      rw [hr]
      obtain ⟨_, hle, hmax⟩ := floor_spec cs i p[i]
      exact ⟨hmax _ (ends hc i).1 (h i).1, Nat.lt_of_le_of_lt hle (h i).2⟩
  exact decide_eq_decide.mpr same

/-- Stream the Cartesian product; stop at the first counterexample. -/
def scan (shape : Point n) (cs : List (Chunk n)) : List (Fin n) → Point n → Option (Point n)
  | [], p => if (owners cs p).length = 1 then none else some p
  | i :: rest, p => (samples shape cs i).findSome?
      fun x => scan shape cs rest (p.set i.val x)

private theorem scan_none {shape : Point n} {cs : List (Chunk n)}
    {axes : List (Fin n)} {seed p : Point n} (h : scan shape cs axes seed = none)
    (sample : ∀ i, p[i] ∈ samples shape cs i)
    (fixed : ∀ i : Fin n, i ∉ axes → seed[i] = p[i]) :
    (owners cs p).length = 1 := by
  induction axes generalizing seed with
  | nil =>
    have eq : seed = p := Vector.ext (fun i hi => fixed ⟨i, hi⟩ (by simp))
    simpa [scan, eq] using h
  | cons i rest ih =>
    rw [scan, List.findSome?_eq_none_iff] at h
    apply ih (h p[i] (sample i))
    intro j hj
    by_cases he : i = j
    · simp [he]
    · simpa [Fin.val_ne_of_ne he] using fixed j (by simp [Ne.symm he, hj])

private theorem scan_some {shape : Point n} {cs : List (Chunk n)}
    {axes : List (Fin n)} {seed p : Point n} (h : scan shape cs axes seed = some p)
    (fixed : ∀ i : Fin n, i ∉ axes → seed[i] < shape[i]) :
    Inside shape p ∧ (owners cs p).length ≠ 1 := by
  induction axes generalizing seed with
  | nil =>
    rw [scan] at h
    split at h
    · contradiction
    · cases h
      exact ⟨fun i => fixed i (by simp), by assumption⟩
  | cons i rest ih =>
    rw [scan] at h
    obtain ⟨x, hx, hs⟩ := List.exists_of_findSome?_eq_some h
    apply ih hs
    intro j hj
    by_cases he : i = j
    · subst j
      simpa using (of_decide_eq_true (List.mem_filter.mp hx).2 : x < shape[i])
    · simpa [Fin.val_ne_of_ne he] using fixed j (by simp [Ne.symm he, hj])

end Grid

def badCell? (shape : Point n) (cs : List (Chunk n)) : Option (Point n) :=
  Grid.scan shape cs (List.finRange n) (Vector.replicate n 0)

theorem badCell_witness {shape p : Point n} {cs : List (Chunk n)}
    (h : badCell? shape cs = some p) : Inside shape p ∧ (owners cs p).length ≠ 1 :=
  Grid.scan_some h (fun i hi => False.elim (hi (List.mem_finRange i)))

theorem badCell_none_iff (shape : Point n) (cs : List (Chunk n)) :
    badCell? shape cs = none ↔ ∀ p, Inside shape p → (owners cs p).length = 1 := by
  constructor
  · intro h p hp
    rw [← Grid.representative_owners cs p]
    exact Grid.scan_none h (Grid.representative_mem cs hp)
      (fun i hi => False.elim (hi (List.mem_finRange i)))
  · intro h
    cases he : badCell? shape cs with
    | none => rfl
    | some p =>
      obtain ⟨hp, hbad⟩ := badCell_witness he
      exact False.elim (hbad (h p hp))

def layoutOK (shape : Point n) (cs : List (Chunk n)) : Bool :=
  (cs.all fun c => decide (c.Fits shape)) && (badCell? shape cs).isNone

/-- The executable finite check decides a specification quantified over *all* points. -/
theorem layoutOK_iff (shape : Point n) (cs : List (Chunk n)) :
    layoutOK shape cs = true ↔ Partition shape cs := by
  simp only [layoutOK, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    Option.isNone_iff_eq_none, badCell_none_iff]
  exact ⟨fun ⟨fit, uniq⟩ => ⟨fit, uniq⟩, fun h => ⟨h.fits, h.unique⟩⟩

end Reshard
