import Std

/-!
An axis-aligned, half-open model of a DCP tensor read. `Index.offset` is global.
Read-item offsets are **local** to the two named chunks. All lengths count
elements. The rank is shared by every vector, including coordinates.
-/
namespace Reshard

abbrev Point (n : Nat) := Vector Nat n

structure Index (n : Nat) where
  fqn : String
  offset : Point n
  index : Nat
  deriving DecidableEq, Repr

structure Chunk (n : Nat) where
  key : Index n
  sizes : Point n
  deriving DecidableEq, Repr

structure Item (n : Nat) where
  storage_index : Index n
  dest_index : Index n
  storage_offsets : Point n
  dest_offsets : Point n
  lengths : Point n
  deriving DecidableEq, Repr

variable {n : Nat}

/-- Per-axis bounds of a zero-based tensor. -/
abbrev Inside (shape p : Point n) : Prop := ∀ i : Fin n, p[i] < shape[i]

def add (a b : Point n) : Point n := Vector.ofFn fun i => a[i] + b[i]

def sub (a b : Point n) : Point n := Vector.ofFn fun i => a[i] - b[i]

def Chunk.stop (c : Chunk n) (i : Fin n) : Nat := c.key.offset[i] + c.sizes[i]

abbrev Chunk.Covers (c : Chunk n) (p : Point n) : Prop :=
  ∀ i : Fin n, c.key.offset[i] ≤ p[i] ∧ p[i] < c.stop i

abbrev Chunk.Fits (c : Chunk n) (shape : Point n) : Prop :=
  ∀ i : Fin n, 0 < c.sizes[i] ∧ c.stop i ≤ shape[i]

theorem Chunk.inside {c : Chunk n} {shape p : Point n} (fit : c.Fits shape)
    (hit : c.Covers p) : Inside shape p :=
  fun i => Nat.lt_of_lt_of_le (hit i).2 (fit i).2

abbrev Overlap (s d : Chunk n) : Prop :=
  ∀ i : Fin n, max s.key.offset[i] d.key.offset[i] < min (s.stop i) (d.stop i)

/-- One canonical DCP-shaped read; the planner keeps it exactly for overlapping pairs. -/
def intersection (s d : Chunk n) : Item n :=
  let lo := Vector.ofFn fun i : Fin n => max s.key.offset[i] d.key.offset[i]
  let hi := Vector.ofFn fun i : Fin n => min (s.stop i) (d.stop i)
  ⟨s.key, d.key, sub lo s.key.offset, sub lo d.key.offset, sub hi lo⟩

/-- Absolute first coordinate written by this item. -/
def Item.start (r : Item n) : Point n := add r.dest_index.offset r.dest_offsets

abbrev Item.Writes (r : Item n) (p : Point n) : Prop :=
  ∀ i : Fin n, r.start[i] ≤ p[i] ∧ p[i] < r.start[i] + r.lengths[i]

def Item.sourceAt (r : Item n) (p : Point n) : Point n :=
  add r.storage_offsets (sub p r.start)

def Item.destAt (r : Item n) (p : Point n) : Point n :=
  add r.dest_offsets (sub p r.start)

theorem intersection_start (s d : Chunk n) (i : Fin n) :
    (intersection s d).start[i] = max s.key.offset[i] d.key.offset[i] := by
  simp [Item.start, add, intersection, sub]
  omega

theorem intersection_lengths (s d : Chunk n) (i : Fin n) :
    (intersection s d).lengths[i] =
      min (s.stop i) (d.stop i) - max s.key.offset[i] d.key.offset[i] := by
  simp [intersection, sub]

/-- For every possible coordinate, the write footprint is exactly the intersection. -/
theorem intersection_writes_iff (s d : Chunk n) (p : Point n) :
    (intersection s d).Writes p ↔ s.Covers p ∧ d.Covers p := by
  constructor
  · intro h
    constructor <;> intro i <;> specialize h i <;>
      rw [intersection_start, intersection_lengths] at h <;> omega
  · rintro ⟨hs, hd⟩ i
    rw [intersection_start, intersection_lengths]
    specialize hs i
    specialize hd i
    omega

theorem covers_overlap {s d : Chunk n} {p : Point n}
    (hs : s.Covers p) (hd : d.Covers p) : Overlap s d := by
  intro i
  specialize hs i
  specialize hd i
  omega

/-- A read cannot be empty or run off the end of either buffer. -/
theorem intersection_fits {s d : Chunk n} (h : Overlap s d) (i : Fin n) :
    let r := intersection s d
    0 < r.lengths[i] ∧
    r.storage_offsets[i] + r.lengths[i] ≤ s.sizes[i] ∧
    r.dest_offsets[i] + r.lengths[i] ≤ d.sizes[i] := by
  specialize h i
  simp [Chunk.stop] at h
  simp [intersection, sub, Chunk.stop]
  omega

/-- Offsets of any element within the copy identify the *same* global cell. -/
theorem intersection_agrees (s d : Chunk n) (delta : Point n) :
    let r := intersection s d
    add s.key.offset (add r.storage_offsets delta) =
      add d.key.offset (add r.dest_offsets delta) := by
  apply Vector.ext
  intro i hi
  simp [add, intersection, sub]
  omega

/-- Executable lookup yields in-bounds coordinates that round-trip on both sides. -/
theorem intersection_coordinates {s d : Chunk n} {p : Point n}
    (hit : (intersection s d).Writes p) :
    let r := intersection s d
    Inside s.sizes (r.sourceAt p) ∧ Inside d.sizes (r.destAt p) ∧
      add r.storage_index.offset (r.sourceAt p) = p ∧
      add r.dest_index.offset (r.destAt p) = p := by
  obtain ⟨hs, hd⟩ := (intersection_writes_iff s d p).mp hit
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro i
    specialize hs i
    specialize hd i
    simp [Item.sourceAt, add, sub, Item.start, intersection, Chunk.stop] at hs hd ⊢
    omega
  · intro i
    specialize hs i
    specialize hd i
    simp [Item.destAt, add, sub, Item.start, intersection, Chunk.stop] at hs hd ⊢
    omega
  · apply Vector.ext
    intro j hj
    specialize hs ⟨j, hj⟩
    specialize hd ⟨j, hj⟩
    simp [Item.sourceAt, add, sub, Item.start, intersection, Chunk.stop] at hs hd ⊢
    omega
  · apply Vector.ext
    intro j hj
    specialize hs ⟨j, hj⟩
    specialize hd ⟨j, hj⟩
    simp [Item.destAt, add, sub, Item.start, intersection, Chunk.stop] at hs hd ⊢
    omega

end Reshard
