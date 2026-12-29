import Reshard.Layout

/-! The DCP nested-loop planner and an order-insensitive, multiplicity-sensitive checker. -/
namespace Reshard

variable {n : Nat}

def readsFor (saved : List (Chunk n)) (d : Chunk n) : List (Item n) :=
  (saved.filter fun s => decide (Overlap s d)).map fun s => intersection s d

def plan (saved target : List (Chunk n)) : List (Item n) :=
  target.flatMap (readsFor saved)

/-- All write occurrences reaching one absolute coordinate, in execution order. -/
def writing (items : List (Item n)) (p : Point n) : List (Item n) :=
  items.filter fun r => decide (r.Writes p)

/-- A write belongs to the plan precisely when it comes from a nonempty intersection. -/
theorem mem_plan {saved target : List (Chunk n)} {r : Item n} :
    r ∈ plan saved target ↔
      ∃ d ∈ target, ∃ s ∈ saved, Overlap s d ∧ intersection s d = r := by
  simp [plan, readsFor, List.mem_flatMap, List.mem_map, and_assoc]

private theorem writing_readsFor (saved : List (Chunk n)) (d : Chunk n) (p : Point n) :
    writing (readsFor saved d) p =
      if d.Covers p then (owners saved p).map fun s => intersection s d else [] := by
  unfold writing readsFor
  rw [List.filter_map, List.filter_filter]
  split
  next hd =>
    congr 1
    apply List.filter_congr
    intro s _
    apply Bool.eq_iff_iff.mpr
    simp only [Bool.and_eq_true, Function.comp_apply, decide_eq_true_eq,
      intersection_writes_iff]
    exact ⟨fun h => h.1.1, fun hs => ⟨⟨hs, hd⟩, covers_overlap hs hd⟩⟩
  next hd =>
    rw [List.map_eq_nil_iff, List.filter_eq_nil_iff]
    intro s _
    simp [intersection_writes_iff, hd]

/-- Factor the set of writers as the Cartesian product of the two ownership lists.
This identity also describes how overlapping layouts would duplicate writes. -/
theorem writing_plan (saved target : List (Chunk n)) (p : Point n) :
    writing (plan saved target) p =
      (owners target p).flatMap (fun d => (owners saved p).map fun s => intersection s d) := by
  induction target with
  | nil => simp [writing, plan, owners]
  | cons d ds ih =>
    change writing (readsFor saved d ++ plan saved ds) p = _
    rw [show writing (readsFor saved d ++ plan saved ds) p =
        writing (readsFor saved d) p ++ writing (plan saved ds) p from List.filter_append _ _,
      writing_readsFor, ih]
    by_cases h : d.Covers p
    · rw [ite_eq_left h]
      simp [owners, decide_eq_true h]
    · simp [owners, h]

structure Valid (shape : Point n) (saved target : List (Chunk n)) (items : List (Item n)) : Prop where
  sources : Partition shape saved
  destinations : Partition shape target
  perm : items.Perm (plan saved target)

/-- Reordered DCP reads are fine. Splits, duplicate entries and shifted offsets are rejected. -/
def checkPlan (shape : Point n) (saved target : List (Chunk n)) (items : List (Item n)) : Bool :=
  layoutOK shape saved && layoutOK shape target && decide (items.Perm (plan saved target))

theorem checkPlan_iff (shape : Point n) (saved target : List (Chunk n)) (items : List (Item n)) :
    checkPlan shape saved target items = true ↔ Valid shape saved target items := by
  simp only [checkPlan, Bool.and_eq_true, layoutOK_iff, decide_eq_true_eq]
  exact ⟨fun ⟨⟨s, d⟩, p⟩ => ⟨s, d, p⟩, fun v => ⟨⟨v.sources, v.destinations⟩, v.perm⟩⟩

theorem plan_valid {shape : Point n} {saved target : List (Chunk n)}
    (sources : Partition shape saved) (destinations : Partition shape target) :
    Valid shape saved target (plan saved target) :=
  ⟨sources, destinations, List.Perm.refl _⟩

variable {shape : Point n} {saved target : List (Chunk n)} {items : List (Item n)}
  {r : Item n} {p : Point n}

/-- All item extents are positive and the entire copy fits in both chunks. -/
theorem Valid.read_safe (v : Valid shape saved target items) (hr : r ∈ items) :
    ∃ s ∈ saved, ∃ d ∈ target, r.storage_index = s.key ∧ r.dest_index = d.key ∧
      ∀ i : Fin n, 0 < r.lengths[i] ∧
        r.storage_offsets[i] + r.lengths[i] ≤ s.sizes[i] ∧
        r.dest_offsets[i] + r.lengths[i] ≤ d.sizes[i] := by
  obtain ⟨d, hd, s, hs, hov, rfl⟩ := mem_plan.mp (v.perm.mem_iff.mp hr)
  exact ⟨s, hs, d, hd, rfl, rfl, intersection_fits hov⟩

theorem Valid.single_writer (v : Valid shape saved target items) {s d : Chunk n}
    (hs : owners saved p = [s]) (hd : owners target p = [d]) :
    writing items p = [intersection s d] := by
  have hp : (writing items p).Perm (writing (plan saved target) p) :=
    v.perm.filter (fun r : Item n => decide (r.Writes p))
  rw [writing_plan, hs, hd] at hp
  exact List.perm_singleton.mp hp

/-- Exact coverage, multiplicity one, correct local addresses and both global round trips. -/
theorem Valid.exactly_once (v : Valid shape saved target items) (hp : Inside shape p) :
    ∃ r, writing items p = [r] ∧
      (∃ s ∈ saved, r.storage_index = s.key ∧ Inside s.sizes (r.sourceAt p)) ∧
      (∃ d ∈ target, r.dest_index = d.key ∧ Inside d.sizes (r.destAt p)) ∧
      add r.storage_index.offset (r.sourceAt p) = p ∧
      add r.dest_index.offset (r.destAt p) = p := by
  obtain ⟨s, so, sm, sh⟩ := v.sources.owner hp
  obtain ⟨d, ds, dm, dh⟩ := v.destinations.owner hp
  obtain ⟨is, id, es, ed⟩ := intersection_coordinates
    ((intersection_writes_iff s d p).mpr ⟨sh, dh⟩)
  exact ⟨intersection s d, v.single_writer so ds, ⟨s, sm, rfl, is⟩, ⟨d, dm, rfl, id⟩, es, ed⟩

theorem Valid.no_writer_outside (v : Valid shape saved target items) (hp : ¬ Inside shape p) :
    writing items p = [] := by
  have h : (writing items p).Perm (writing (plan saved target) p) :=
    v.perm.filter (fun r : Item n => decide (r.Writes p))
  rw [writing_plan, v.destinations.outside hp] at h
  exact List.perm_nil.mp h

/-- Inserting even an exact duplicate into a valid trace invalidates it. -/
theorem Valid.reject_extra (v : Valid shape saved target items) (extra : Item n) :
    checkPlan shape saved target (extra :: items) = false := by
  apply Bool.eq_false_iff.mpr
  intro h
  have h1 := ((checkPlan_iff _ _ _ _).mp h).perm.length_eq
  have h2 := v.perm.length_eq
  rw [List.length_cons] at h1
  omega

end Reshard
