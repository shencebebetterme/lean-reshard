import Reshard.Geometry

/-! The integer replay format uses dense, row-major chunks. The coordinate
conversion is bijective on in-bounds positions, including rank-zero scalars. -/
namespace Reshard.RowMajor

private def flatten : List Nat → List Nat → Nat
  | _ :: ds, q :: qs => flatten ds qs + ds.prod * q
  | _, _ => 0

private def expand : List Nat → Nat → List Nat
  | [], _ => []
  | _ :: ds, k => k / ds.prod :: expand ds (k % ds.prod)

private theorem expand_length (ds : List Nat) (k : Nat) :
    (expand ds k).length = ds.length := by
  induction ds generalizing k <;> simp [expand, *]

private theorem flatten_spec (ds qs : List Nat) (len : ds.length = qs.length)
    (inside : ∀ i (hi : i < qs.length) (hd : i < ds.length), qs[i] < ds[i]) :
    flatten ds qs < ds.prod ∧ expand ds (flatten ds qs) = qs := by
  induction ds generalizing qs with
  | nil =>
    have : qs = [] := by simpa using len.symm
    simp [this, expand, flatten]
  | cons d ds ih =>
    cases qs with
    | nil => simp at len
    | cons q qs =>
      have hd : q < d := inside 0 (by simp) (by simp)
      obtain ⟨hnum, heq⟩ := ih qs (by simpa using len)
        (fun i hi hj => inside (i+1) (by simpa) (by simpa))
      have pos := Nat.lt_of_le_of_lt (Nat.zero_le _) hnum
      rw [flatten, List.prod_cons, expand]
      rw [← Nat.div_lt_iff_lt_mul pos, Nat.add_mul_div_left _ _ pos, Nat.div_eq_of_lt hnum,
        Nat.zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hnum, heq]
      exact ⟨hd, rfl⟩

private theorem expand_spec (ds : List Nat) (k : Nat) (hk : k < ds.prod) :
    (∀ i (hi : i < (expand ds k).length) (hd : i < ds.length), (expand ds k)[i] < ds[i]) ∧
    flatten ds (expand ds k) = k := by
  induction ds generalizing k with
  | nil =>
    simp [expand, flatten] at *
    omega
  | cons d ds ih =>
    rw [List.prod_cons] at hk
    have pos : 0 < ds.prod := by
      by_cases h : ds.prod = 0
      · simp [h] at hk
      · omega
    obtain ⟨hin, heq⟩ := ih (k % ds.prod) (Nat.mod_lt k pos)
    constructor
    · intro i hi hd
      cases i with
      | zero => exact (Nat.div_lt_iff_lt_mul pos).mpr hk
      | succ j => exact hin j (by simpa [expand] using hi) (by simpa using hd)
    · rw [expand, flatten, heq, Nat.mod_add_div]

variable {n : Nat}

def number (shape q : Point n) : Nat := flatten shape.toList q.toList

def position (shape : Point n) (k : Nat) : Point n :=
  ⟨(expand shape.toList k).toArray, by simp [expand_length]⟩

theorem number_spec {shape q : Point n} (h : Inside shape q) :
    number shape q < shape.toList.prod ∧ position shape (number shape q) = q := by
  obtain ⟨hnum, heq⟩ := flatten_spec shape.toList q.toList (by simp)
    (fun i hi _ => by
      have hi' : i < n := by simpa using hi
      simpa using h ⟨i, hi'⟩)
  exact ⟨hnum, Vector.toList_inj.mp (by simp [position, number, heq])⟩

theorem position_spec {shape : Point n} {k : Nat} (hk : k < shape.toList.prod) :
    Inside shape (position shape k) ∧ number shape (position shape k) = k := by
  obtain ⟨hin, heq⟩ := expand_spec shape.toList k hk
  constructor
  · intro i
    have hi := hin i.val (by simp [expand_length]) (by simp)
    simpa [position] using hi
  · simpa [number, position] using heq

end Reshard.RowMajor
