import Reshard.Optimizer

/-!
A backend can choose its scalar operations, but repeated arguments to one
operation must give the same result. These necessary conditions do not
implement or infer a backend's floating-point arithmetic.
-/
namespace Reshard.Continuation
open Optimizer

/-- A scalar call before any increment of the parameter clock. -/
structure Update where
  options : Options
  step : Nat
  before : Cell
  gradient : Nat
  after : Cell

namespace Update

/-- Neither moment depends on the weight, clock, learning rate, other
moment or other beta. In particular distinct parameters can share a key. -/
def firstKey (u : Update) := [u.before.first, u.gradient, u.options.beta1]
def secondKey (u : Update) := [u.before.second, u.gradient, u.options.beta2]

/-- For the weight we need every scalar argument, including the rate
applied on this step. Equal rounded output moments alone do not suffice. -/
def weightKey (u : Update) :=
  [u.before.weight, u.gradient, u.before.first, u.before.second, u.step,
   u.options.lr, u.options.beta1, u.options.beta2, u.options.eps, u.options.decay]

def Functional (xs : List Update) (key : Update → List Nat) (value : Update → Nat) : Prop :=
  ∀ x ∈ xs, ∀ y ∈ xs, key x = key y → value x = value y

def Consistent (xs : List Update) : Prop :=
  Functional xs firstKey (·.after.first) ∧
  Functional xs secondKey (·.after.second) ∧
  Functional xs weightKey (·.after.weight)

def Realizes (a : Arithmetic) (xs : List Update) : Prop :=
  ∀ x ∈ xs, x.after = adamW a x.options x.step x.before x.gradient

/-- The three functional dependencies follow from the actual definition
of AdamW for *any* fixed scalar arithmetic, with no assumptions on rounding. -/
theorem necessary {xs : List Update} {a : Arithmetic} (h : Realizes a xs) : Consistent xs := by
  refine ⟨?_, ?_, ?_⟩
  · intro x hx y hy same
    simp only [firstKey, List.cons.injEq, and_true] at same
    simp only [h x hx, h y hy, adamW, same.1, same.2.1, same.2.2]
  · intro x hx y hy same
    simp only [secondKey, List.cons.injEq, and_true] at same
    simp only [h x hx, h y hy, adamW, same.1, same.2.1, same.2.2]
  · intro x hx y hy same
    simp only [weightKey, List.cons.injEq, and_true] at same
    obtain ⟨w,g,m,v,s,lr,b₁,b₂,eps,d⟩ := same
    simp only [h x hx, h y hy, adamW, w, g, m, v, s, lr, b₁, b₂, eps, d]

/-- Insert one result per key, then check *all* observations against it.
The tree keeps replay subquadratic even when every cell has a distinct key. -/
private def table (key : Update → List Nat) (value : Update → Nat) (xs : List Update) :
    Std.TreeMap (List Nat) Nat :=
  xs.foldr (fun x m => m.insert (key x) (value x)) ∅

private def checkField (xs : List Update) (key : Update → List Nat) (value : Update → Nat) :=
  let m := table key value xs
  xs.all fun x => decide (m[key x]? = some (value x))

private theorem checkField_iff (xs : List Update) (key : Update → List Nat)
    (value : Update → Nat) : checkField xs key value = true ↔ Functional xs key value := by
  simp only [checkField, List.all_eq_true, decide_eq_true_eq]
  constructor
  · intro h x hx y hy same
    have eq := h x hx
    rw [same, h y hy] at eq
    exact Option.some.inj eq.symm
  · intro h x hx
    induction xs with
    | nil => simp at hx
    | cons y ys ih =>
      change ((table key value ys).insert (key y) (value y))[key x]? = _
      simp only [Std.TreeMap.getElem?_insert, Std.compare_eq_iff_eq]
      split
      · next same => rw [h y (.head _) x hx same]
      · next diff =>
        rcases List.mem_cons.mp hx with rfl | mem
        · exact absurd rfl diff
        · exact ih (fun a ha b hb => h a (.tail _ ha) b (.tail _ hb)) mem

def check (xs : List Update) : Bool :=
  checkField xs firstKey (·.after.first) &&
  checkField xs secondKey (·.after.second) &&
  checkField xs weightKey (·.after.weight)

theorem check_iff {xs : List Update} : check xs = true ↔ Consistent xs := by
  simp only [check, Bool.and_eq_true, checkField_iff, Consistent, and_assoc]

theorem impossible {xs : List Update} (bad : check xs = false) :
    ¬ ∃ a, Realizes a xs := by
  rintro ⟨_, h⟩
  exact Bool.noConfusion (bad.symm.trans (check_iff.mpr (necessary h)))

end Update
end Reshard.Continuation
