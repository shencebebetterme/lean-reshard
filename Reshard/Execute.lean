import Reshard.Plan

/-!
A functional readout of the result of applying copies in order. Buffer keys
include the tensor name, chunk offset and index hint. Payloads are arbitrary;
we assume a stable, immutable source and no conversion of individual values.
-/
namespace Reshard

variable {n : Nat} {α : Type}

abbrev Buffers (n : Nat) (α : Type) := Index n → Point n → α

/-- Logical tensor contents agree with all in-bounds cells of the named buffers. -/
def Represents (cs : List (Chunk n)) (data : Buffers n α) (tensor : Point n → α) : Prop :=
  ∀ c ∈ cs, ∀ q, Inside c.sizes q → data c.key q = tensor (add c.key.offset q)

/-- Last write wins at the queried destination address. -/
def execute (items : List (Item n)) (source initial : Buffers n α) : Buffers n α :=
  fun k q =>
    let p := add k.offset q
    items.foldl (fun acc r => if r.dest_index = k ∧ r.Writes p then
      source r.storage_index (r.sourceAt p) else acc) (initial k q)

private theorem fold_writers (items : List (Item n)) (source : Buffers n α) (k : Index n)
    (p : Point n) (seed : α) :
    items.foldl (fun acc r => if r.dest_index = k ∧ r.Writes p then
      source r.storage_index (r.sourceAt p) else acc) seed =
    (writing items p).foldl (fun acc r => if r.dest_index = k then
      source r.storage_index (r.sourceAt p) else acc) seed := by
  induction items generalizing seed with
  | nil => rfl
  | cons r rest ih =>
    rw [List.foldl_cons, ih]
    unfold writing
    by_cases hr : r.Writes p
    · rw [List.filter_cons_of_pos (p := fun x : Item n => decide (x.Writes p)) (decide_eq_true hr), List.foldl_cons]
      simp [and_iff_left hr]
    · simp [hr]

theorem execute_eq_of_writing_eq {a b : List (Item n)} {k : Index n} {q : Point n}
    (source initial : Buffers n α)
    (h : writing a (add k.offset q) = writing b (add k.offset q)) :
    execute a source initial k q = execute b source initial k q := by
  unfold execute
  rw [fold_writers, fold_writers b, h]

theorem target_covers {d : Chunk n} {q : Point n} (hq : Inside d.sizes q) :
    d.Covers (add d.key.offset q) := by
  intro i
  specialize hq i
  simp [add, Chunk.stop]
  exact hq

variable {shape : Point n} {saved target : List (Chunk n)} {items : List (Item n)}

/-- Every destination buffer cell receives the matching logical tensor value, independent
of the initial destination contents or the order of valid reads. -/
theorem Valid.reassembles (v : Valid shape saved target items) {source : Buffers n α}
    {tensor : Point n → α} (hs : Represents saved source tensor) (initial : Buffers n α) :
    Represents target (execute items source initial) tensor := by
  intro d hd q hq
  let p := add d.key.offset q
  have hit : d.Covers p := target_covers hq
  have hp := Chunk.inside (v.destinations.fits d hd) hit
  obtain ⟨s, so, sm, sh⟩ := v.sources.owner hp
  obtain ⟨d', ds, _, _⟩ := v.destinations.owner hp
  have mem := mem_owners.mpr ⟨hd, hit⟩
  rw [ds, List.mem_singleton] at mem
  subst d'
  obtain ⟨is, _, es, _⟩ := intersection_coordinates
    ((intersection_writes_iff s d p).mpr ⟨sh, hit⟩)
  have value := hs s sm _ is
  change add s.key.offset ((intersection s d).sourceAt p) = p at es
  rw [es] at value
  unfold execute
  rw [fold_writers, v.single_writer so ds, List.foldl_cons, List.foldl_nil]
  exact (ite_eq_left (show (intersection s d).dest_index = d.key from rfl)).trans value

/-- Main checker-to-execution guarantee. This includes validation of both layouts. -/
theorem checkPlan_reassembles (accepted : checkPlan shape saved target items = true)
    {source : Buffers n α} {tensor : Point n → α} (hs : Represents saved source tensor)
    (initial : Buffers n α) :
    Represents target (execute items source initial) tensor :=
  ((checkPlan_iff _ _ _ _).mp accepted).reassembles hs initial

/-- Loading through an intermediate partition agrees with a direct reshard. -/
theorem via_intermediate {middle : List (Chunk n)} {first second direct : List (Item n)}
    (ha : Valid shape saved middle first) (hb : Valid shape middle target second)
    (hc : Valid shape saved target direct) {source : Buffers n α} {tensor : Point n → α}
    (hs : Represents saved source tensor) (tmp initial : Buffers n α) :
    ∀ d ∈ target, ∀ q, Inside d.sizes q →
      execute second (execute first source tmp) initial d.key q =
      execute direct source initial d.key q := by
  intro d hd q hq
  rw [hb.reassembles (ha.reassembles hs tmp) initial d hd q hq,
      hc.reassembles hs initial d hd q hq]

end Reshard
