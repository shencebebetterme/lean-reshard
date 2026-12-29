import Std

/-! AdamW resume records. A key is the sequence of Unicode scalar values in
a parameter's fully qualified name. Numeric tensor payloads are raw words. -/
namespace Reshard.Optimizer

abbrev Key := List Nat

structure Options where
  lr : Nat
  beta1 : Nat
  beta2 : Nat
  eps : Nat
  decay : Nat
  deriving DecidableEq

structure Metadata where
  name : Key
  shape : List Nat
  group : Nat
  options : Options
  step : Nat
  deriving DecidableEq

structure Cell where
  weight : Nat
  first : Nat
  second : Nat
  deriving DecidableEq

structure Route where
  rank : Nat
  offset : Nat
  count : Nat
  deriving DecidableEq

structure Parameter where
  info : Metadata
  target : List Route
  cells : List Cell
  deriving DecidableEq

structure Shard where
  rank : Nat
  offset : Nat
  cells : List Cell

structure Loaded where
  info : Metadata
  origin : Key
  shards : List Shard

def Loaded.assemble (q : Loaded) : Parameter :=
  ⟨q.info, q.shards.map (fun s => ⟨s.rank, s.offset, s.cells.length⟩),
    q.shards.flatMap Shard.cells⟩

structure Trace where
  world : Nat
  saved : List Parameter
  loaded : List Loaded

def lookup (ps : List Parameter) (name : Key) :=
  ps.find? fun p => decide (p.info.name = name)

/-- Increasing global offsets, independent of the rank permutation. -/
def packed : Nat → List Shard → Bool
  | _, [] => true
  | start, s :: ss => decide (s.offset = start) && !s.cells.isEmpty &&
      packed (start + s.cells.length) ss

def wellFormed (world : Nat) (q : Loaded) : Bool :=
  !q.info.name.isEmpty && decide (q.origin = q.info.name) &&
  !(q.info.shape.contains 0) && decide (q.info.shape.prod = q.assemble.cells.length) &&
  decide (q.shards.map Shard.rank).Nodup &&
  (q.shards.all fun s => decide (s.rank < world)) && packed 0 q.shards

def consistent (ps : List Parameter) : Bool :=
  ps.all fun p => ps.all fun q =>
    decide (p.info.group ≠ q.info.group ∨ p.info.options = q.info.options)

/-- The profile assigns nonempty groups consecutive indices and uses finite,
nonnegative binary64 hyperparameters. Both encodings of zero are admitted. -/
def Options.inDomain (o : Options) : Bool :=
  let nonnegBelow := fun (x bound : Nat) => decide (x < bound ∨ x = 0x8000000000000000)
  [o.lr, o.eps, o.decay].all (fun x => nonnegBelow x 0x7ff0000000000000) &&
    [o.beta1, o.beta2].all (fun x => nonnegBelow x 0x3ff0000000000000)

def supported (ps : List Parameter) : Bool :=
  ps.all fun p =>
    p.info.options.inDomain && decide (p.info.step < 2^24) &&
    (decide (p.info.group = 0) || ps.any fun q => decide (q.info.group + 1 = p.info.group)) &&
    p.cells.all fun c => decide (c.weight < 2^32 ∧ c.first < 2^32 ∧ c.second < 2^32)

def names (ps : List Parameter) := ps.map (fun p => p.info.name)

def check (t : Trace) : Bool :=
  let restored := t.loaded.map Loaded.assemble
  !t.saved.isEmpty && decide (names t.saved).Nodup &&
  decide ((names t.saved).Perm (names restored)) &&
  supported t.saved && consistent t.saved && t.loaded.all (wellFormed t.world) &&
  restored.all fun p => decide (lookup t.saved p.info.name = some p)

variable {t : Trace}

theorem checked_iff : check t = true ↔
    t.saved ≠ [] ∧ (names t.saved).Nodup ∧
    (names t.saved).Perm (names (t.loaded.map Loaded.assemble)) ∧
    supported t.saved = true ∧ consistent t.saved = true ∧ (∀ q ∈ t.loaded, wellFormed t.world q = true) ∧
    ∀ p ∈ t.loaded.map Loaded.assemble, lookup t.saved p.info.name = some p := by
  simp [check, List.all_eq_true, and_assoc]

/-- Rank-local cell i is the exact weight and both moments at global offset+i. -/
private theorem packed_cell {ss : List Shard} {start : Nat}
    (ok : packed start ss = true) (s : Shard) (hs : s ∈ ss) (i : Nat)
    (hi : i < s.cells.length) :
    start ≤ s.offset ∧ (ss.flatMap Shard.cells)[s.offset + i - start]? = s.cells[i]? := by
  induction ss generalizing start with
  | nil => simp at hs
  | cons a ss ih =>
    simp only [packed, Bool.and_eq_true, decide_eq_true_eq] at ok
    obtain ⟨⟨ha, _⟩, hr⟩ := ok
    rw [List.flatMap_cons]
    rcases List.mem_cons.mp hs with rfl | hm
    · rw [ha, Nat.add_sub_cancel_left, List.getElem?_append_left hi]
      exact ⟨Nat.le_refl _, rfl⟩
    obtain ⟨hle, he⟩ := ih hr hm
    rw [List.getElem?_append_right (by omega), Nat.sub_sub]
    exact ⟨by omega, he⟩

theorem local_cell (ok : check t = true) (q : Loaded) (hq : q ∈ t.loaded)
    (s : Shard) (hs : s ∈ q.shards) (i : Nat) (hi : i < s.cells.length) :
    q.origin = q.info.name ∧ s.rank < t.world ∧
    ∃ p, lookup t.saved q.info.name = some p ∧ p.info = q.info ∧
      (⟨s.rank, s.offset, s.cells.length⟩ : Route) ∈ p.target ∧
      p.cells[s.offset + i]? = some s.cells[i] := by
  obtain ⟨_, _, _, _, _, wf, matchesSaved⟩ := checked_iff.mp ok
  have w := wf q hq
  simp only [wellFormed, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at w
  refine ⟨w.1.1.1.1.1.2, w.1.2 s hs, q.assemble,
    matchesSaved _ (List.mem_map_of_mem hq), rfl, ?_, ?_⟩
  · exact List.mem_map_of_mem (f := fun a : Shard =>
      (⟨a.rank, a.offset, a.cells.length⟩ : Route)) hs
  · exact (packed_cell w.2 s hs i hi).2.trans (List.getElem?_eq_getElem hi)

/-- The live optimizer can enumerate parameters in a different order. -/
theorem by_name (ok : check t = true) :
    lookup (t.loaded.map Loaded.assemble) = lookup t.saved := by
  obtain ⟨_, _, perm, _, _, _, h⟩ := checked_iff.mp ok
  funext k
  unfold lookup
  cases hm : (t.loaded.map Loaded.assemble).find? (fun p => decide (p.info.name = k)) with
  | some p =>
    have hfind := List.find?_some hm
    have hk : p.info.name = k := of_decide_eq_true hfind
    subst k
    exact (h _ (List.mem_of_find?_eq_some hm)).symm
  | none =>
    symm
    apply List.find?_eq_none.mpr
    intro p hp he
    have mem : k ∈ names t.saved := List.mem_map.mpr ⟨p, hp, of_decide_eq_true he⟩
    obtain ⟨q, hq, hk⟩ := List.mem_map.mp (perm.mem_iff.mp mem)
    exact List.find?_eq_none.mp hm q hq (decide_eq_true hk)

/-- Abstract arithmetic on encoded scalars. No IEEE or compiler assumptions
are used in the proof. A backend must implement the same transition on both runs. -/
structure Arithmetic where
  from32 : Nat → Nat
  from64 : Nat → Nat
  to32 : Nat → Nat
  one : Nat
  add : Nat → Nat → Nat
  sub : Nat → Nat → Nat
  mul : Nat → Nat → Nat
  div : Nat → Nat → Nat
  sqrt : Nat → Nat
  pow : Nat → Nat → Nat

def adamW (a : Arithmetic) (o : Options) (step : Nat) (c : Cell) (grad : Nat) : Cell :=
  let b1 := a.from64 o.beta1
  let b2 := a.from64 o.beta2
  let lr := a.from64 o.lr
  let g := a.from32 grad
  let blend := fun β x y => a.add (a.mul β x) (a.mul (a.sub a.one β) y)
  let m := blend b1 (a.from32 c.first) g
  let v := blend b2 (a.from32 c.second) (a.mul g g)
  let correct := fun β x => a.div x (a.sub a.one (a.pow β (step + 1)))
  let denom := a.add (a.sqrt (correct b2 v)) (a.from64 o.eps)
  let decayed := a.mul (a.from32 c.weight) (a.sub a.one (a.mul lr (a.from64 o.decay)))
  ⟨a.to32 (a.sub decayed (a.mul lr (a.div (correct b1 m) denom))), a.to32 m, a.to32 v⟩

abbrev Snapshot := Key → Option Parameter

/-- The gradient may depend on *all* parameters and external execution context. -/
def advance {Context : Type} (a : Arithmetic) (gradient : Context → Snapshot → Key → Nat → Nat)
    (ctx : Context) (ps : Snapshot) (k : Key) : Option Parameter :=
  (ps k).map fun p =>
    { p with
      info := { p.info with step := p.info.step + 1 }
      cells := p.cells.mapIdx fun i c => adamW a p.info.options p.info.step c (gradient ctx ps k i) }

theorem next_step {Context : Type} (ok : check t = true)
    (a : Arithmetic) (gradient : Context → Snapshot → Key → Nat → Nat) (ctx : Context) :
    advance a gradient ctx (lookup (t.loaded.map Loaded.assemble)) =
    advance a gradient ctx (lookup t.saved) := by
  rw [by_name ok]

/-- Updating a shard with its global gradient slice yields the same cell as
an uninterrupted update, including the new moments. -/
theorem next_local {Context : Type} (ok : check t = true)
    (a : Arithmetic) (g : Context → Snapshot → Key → Nat → Nat) (ctx : Context)
    (q : Loaded) (hq : q ∈ t.loaded) (s : Shard) (hs : s ∈ q.shards) (i : Nat)
    (hi : i < s.cells.length) :
    let k := q.info.name
    let j := s.offset + i
    ((advance a g ctx (lookup t.saved) k).bind fun p => p.cells[j]?) =
      some (adamW a q.info.options q.info.step s.cells[i]
        (g ctx (lookup (t.loaded.map Loaded.assemble)) k j)) := by
  obtain ⟨_, _, p, hp, hm, _, hc⟩ := local_cell ok q hq s hs i hi
  simp only [advance, hp, Option.map_some, Option.bind_some,
    List.getElem?_mapIdx, hc, hm, by_name ok]

/-- Execute the update locally. The gradient index comes from the reported
shard offset, independent of its position in the list. -/
def updateShard (f : Nat → Cell → Cell) (s : Shard) : Shard :=
  { s with cells := s.cells.mapIdx (fun i => f (s.offset + i)) }

private theorem update_packed {ss : List Shard} {start : Nat} (ok : packed start ss = true)
    (f : Nat → Cell → Cell) :
    ((ss.map (updateShard f)).flatMap Shard.cells) =
    (ss.flatMap Shard.cells).mapIdx (fun i => f (start + i)) := by
  induction ss generalizing start with
  | nil => simp
  | cons s ss ih =>
    simp only [packed, Bool.and_eq_true, decide_eq_true_eq] at ok
    rw [List.map_cons, List.flatMap_cons, List.flatMap_cons, List.mapIdx_append, ih ok.2]
    unfold updateShard
    simp only [ok.1.1, Nat.add_assoc, Nat.add_comm s.cells.length]

def advanceLoaded {Context : Type} (a : Arithmetic)
    (g : Context → Snapshot → Key → Nat → Nat) (ctx : Context) (ps : Snapshot)
    (q : Loaded) : Loaded :=
  { q with
    info := { q.info with step := q.info.step + 1 }
    shards := q.shards.map (updateShard fun j c =>
      adamW a q.info.options q.info.step c (g ctx ps q.info.name j)) }

/-- Updating all rank-local buffers and *then* assembling them yields the
uninterrupted parameter, including its target map and incremented step. -/
theorem next_assembled {Context : Type} (ok : check t = true)
    (a : Arithmetic) (g : Context → Snapshot → Key → Nat → Nat) (ctx : Context)
    (q : Loaded) (hq : q ∈ t.loaded) :
    advance a g ctx (lookup t.saved) q.info.name =
    some (advanceLoaded a g ctx (lookup (t.loaded.map Loaded.assemble)) q).assemble := by
  obtain ⟨_, _, _, _, _, wf, matchesSaved⟩ := checked_iff.mp ok
  have w : packed 0 q.shards = true := (Bool.and_eq_true_iff.mp (wf q hq)).2
  have h : lookup t.saved q.info.name = some q.assemble :=
    matchesSaved _ (List.mem_map_of_mem hq)
  simp only [advance, h, Option.map_some, advanceLoaded, by_name ok, Loaded.assemble,
    update_packed w, Nat.zero_add, List.map_map, Function.comp_def]
  simp only [updateShard, List.length_mapIdx]

/-- The entire named result of independent local updates agrees with the
uninterrupted optimizer, including absent keys. -/
theorem next_sharded {Context : Type} (ok : check t = true)
    (a : Arithmetic) (g : Context → Snapshot → Key → Nat → Nat) (ctx : Context) :
    lookup (t.loaded.map (fun q =>
      (advanceLoaded a g ctx (lookup (t.loaded.map Loaded.assemble)) q).assemble)) =
      advance a g ctx (lookup t.saved) := by
  funext k
  let selected := fun q : Loaded => decide (q.info.name = k)
  have select : (t.loaded.find? selected).map Loaded.assemble = lookup t.saved k := by
    rw [← by_name ok]
    unfold lookup
    rw [List.find?_map]
    rfl
  rw [lookup, List.find?_map]
  change (t.loaded.find? selected).map _ = _
  cases hm : t.loaded.find? selected with
  | none =>
    rw [hm] at select
    simp [advance, ← select]
  | some q =>
    have yes := List.find?_some hm
    have hk : q.info.name = k := of_decide_eq_true yes
    rw [← hk]
    exact (next_assembled ok a g ctx q (List.mem_of_find?_eq_some hm)).symm

end Reshard.Optimizer
