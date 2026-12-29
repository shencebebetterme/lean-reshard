import Reshard.UpdateConsistency

/-!
Stochastic continuation of a named AdamW checkpoint. The simulation proof
uses only initial state. The measured rollout has a separate audit so that
observing matching losses or weights is never a premise of the simulation.
-/
namespace Reshard.Continuation

open Optimizer

/-- 5,056 bytes from get_rng_state, packed in little-endian 64-byte blocks.
The first block includes the generator cursor. Sharing equal tails keeps
the certificate small. No semantics for these bytes is assumed in Lean. -/
structure Generator where
  first : Nat
  tail : List Nat
  deriving DecidableEq

def Generator.valid (g : Generator) : Bool :=
  decide (g.first < 2^512 ∧ g.tail.length = 78) && g.tail.all (fun n => decide (n < 2^512))

/-- StepLR in chainable mode. All rates are binary64 words, gamma is 1/2. -/
structure Scheduler where
  period : Nat
  gamma : Nat
  epoch : Nat
  calls : Nat
  initial : List Nat
  rates : List Nat
  deriving DecidableEq

def normal (r : Nat) : Bool := decide (2^52 ≤ r ∧ r < 0x7ff0000000000000)

/-- Halving a positive binary64 normal number whose result stays normal
subtracts one unit of the biased exponent. Reject underflow in the audit. -/
def Scheduler.tick (s : Scheduler) : Scheduler :=
  { s with epoch := s.epoch + 1, calls := s.calls + 1
           rates := if (s.epoch + 1) % s.period = 0
                    then s.rates.map (· - 2^52) else s.rates }

def Scheduler.valid (s : Scheduler) (ps : List Parameter) : Bool :=
  decide (0 < s.period ∧ s.gamma = 0x3fe0000000000000 ∧ s.calls = s.epoch + 1) &&
  s.initial.all normal && s.rates.all normal &&
  decide (s.rates = s.initial.map (· - s.epoch / s.period * 2^52)) &&
  (List.range s.rates.length).all (fun i => ps.any fun p => decide (p.info.group = i)) &&
  ps.all fun p => decide (s.rates[p.info.group]? = some p.info.options.lr)

structure State where
  order : List Nat
  cursor : Nat
  batch : Nat
  rng : Generator
  schedule : Scheduler
  deriving DecidableEq

def State.indices (s : State) := (s.order.drop s.cursor).take s.batch

def State.next (s : State) (rng : Generator) : State :=
  { s with cursor := s.cursor + s.indices.length, rng, schedule := s.schedule.tick }

def State.valid (s : State) (ps : List Parameter) : Bool :=
  decide (s.order.Perm (List.range s.order.length) ∧ s.cursor < s.order.length ∧
    0 < s.batch ∧ s.cursor % s.batch = 0 ∧ s.rng.valid = true) &&
  s.schedule.valid ps

/-- Each frame is one observed CPU update. Gradient words, post-update
triples and step counters follow the *saved* FQN order in both branches. -/
structure Observation where
  ids : List Nat
  mask : List Nat
  loss : Nat
  gradients : List Nat
  cells : List Cell
  steps : List Nat
  rates : List Nat
  nextRates : List Nat
  epoch : Nat
  calls : Nat
  cursor : Nat
  rngIn : Generator
  rng : Generator
  deriving DecidableEq

def Observation.inDomain (f : Observation) : Bool :=
  f.rng.valid && decide (f.loss < 2^32) &&
  f.gradients.all (fun n => decide (n < 2^32)) &&
  f.steps.all (fun n => decide (n ≤ 2^24)) &&
  f.cells.all fun c => decide (c.weight < 2^32 ∧ c.first < 2^32 ∧ c.second < 2^32)

structure Record where
  optimizer : Trace
  saved : State
  restored : State
  reference : List Observation
  resumed : List Observation

/-- The witness used in the simulation refers only to checkpoint inputs. -/
def checkpointOK (t : Record) : Bool :=
  check t.optimizer && t.saved.valid t.optimizer.saved && decide (t.restored = t.saved)

/-- Validate chronology, batch boundaries including the tail, dropout width,
parameter and gradient lengths, optimizer clocks, rates and epoch exhaustion.
Actual masks and floating point computations are externally observed. -/
def history (cells : Nat) (steps : List Nat) (s : State) : List Observation → Bool
  | [] => decide (s.cursor = s.order.length)
  | f :: fs =>
    let after := s.next f.rng
    !s.indices.isEmpty && decide (f.ids = s.indices ∧ f.mask.length = 5 * f.ids.length) &&
    f.mask.all (fun x => decide (x ≤ 1)) &&
    decide (f.gradients.length = cells ∧ f.cells.length = cells ∧
      f.steps = steps.map (· + 1) ∧ f.rates = s.schedule.rates ∧
      f.nextRates = after.schedule.rates ∧ f.epoch = after.schedule.epoch ∧
      f.calls = after.schedule.calls ∧ f.cursor = after.cursor ∧
      f.rngIn = s.rng ∧ f.inDomain = true) &&
    after.schedule.rates.all normal &&
    history cells f.steps after fs

/-- One copy of the saved metadata for each scalar in saved FQN order.
This order does not change when the loaded optimizer permutes parameters. -/
def columns (ps : List Parameter) :=
  ps.flatMap fun p => List.replicate p.cells.length p.info

theorem columns_length (ps : List Parameter) :
    (columns ps).length = (ps.flatMap Parameter.cells).length := by
  induction ps with
  | nil => rfl
  | cons p ps ih => simp [columns] at ih ⊢

/-- Use the applied rate (before StepLR ticks), the incoming cell and
the saved parameter's own clock advanced once per preceding frame. -/
def frameUpdates (ms : List Metadata) (tick : Nat) (prior : List Cell) (f : Observation) :
    List Update :=
  (ms.zip prior).zipWith (fun (m, c) (g, result) =>
    let opts := { m.options with lr := f.rates[m.group]?.getD 0 }
    ⟨opts, m.step + tick, c, g, result⟩) (f.gradients.zip f.cells)

theorem update_at {ms : List Metadata} {tick j : Nat} {prior : List Cell} {f : Observation}
    {m : Metadata} {c result : Cell} {g rate : Nat} (info : ms[j]? = some m)
    (prev : prior[j]? = some c) (grad : f.gradients[j]? = some g) (out : f.cells[j]? = some result)
    (lr : f.rates[m.group]? = some rate) :
    (frameUpdates ms tick prior f)[j]? =
      some ⟨{ m.options with lr := rate }, m.step + tick, c, g, result⟩ := by
  simp only [frameUpdates, List.zip, List.getElem?_zipWith, info, prev, grad, out, lr, Option.getD_some]

def collectUpdates (ms : List Metadata) : Nat → List Cell → List Observation → List Update
  | _, _, [] => []
  | tick, prior, f :: fs =>
    frameUpdates ms tick prior f ++ collectUpdates ms (tick + 1) f.cells fs

def updates (ps : List Parameter) (fs : List Observation) :=
  collectUpdates (columns ps) 0 (ps.flatMap Parameter.cells) fs

/-- The union uses a single deterministic backend for the entire epoch.
The two branches start from the same named checkpoint independently. -/
def Record.updates (t : Record) :=
  Continuation.updates t.optimizer.saved t.reference ++ Continuation.updates t.optimizer.saved t.resumed

private theorem collect_length {cells : Nat} {steps : List Nat} {s : State} {fs : List Observation}
    {ms : List Metadata} {prior : List Cell} {tick : Nat}
    (ok : history cells steps s fs = true) (metaLen : ms.length = cells) (prev : prior.length = cells) :
    (collectUpdates ms tick prior fs).length = fs.length * cells := by
  induction fs generalizing steps s prior tick with
  | nil => simp [collectUpdates]
  | cons f fs ih =>
    simp only [history, Bool.and_eq_true, decide_eq_true_eq] at ok
    obtain ⟨⟨⟨_, ⟨grad, out, _⟩⟩, _⟩, tail⟩ := ok
    rw [collectUpdates, List.length_append, ih tail out]
    simp only [frameUpdates, List.length_zipWith, List.length_zip, grad, out, metaLen, prev, Nat.min_self,
      List.length_cons, Nat.succ_mul, Nat.add_comm]

/-- No zip in the scalar projection can hide a truncated observation. -/
theorem updates_length {ps : List Parameter} {steps : List Nat} {s : State} {fs : List Observation}
    (ok : history (ps.flatMap Parameter.cells).length steps s fs = true) :
    (updates ps fs).length = fs.length * (ps.flatMap Parameter.cells).length :=
  collect_length ok (columns_length ps) rfl

/-- Each recorded group really has a rate at every visited step.
The default in frameUpdates is unreachable on a checked branch. -/
theorem rate_present {ps : List Parameter} {cells : Nat} {steps : List Nat} {s : State}
    {fs : List Observation} (initial : s.schedule.valid ps = true)
    (ok : history cells steps s fs = true) (f : Observation) (hf : f ∈ fs)
    (m : Metadata) (hm : m ∈ columns ps) : m.group < f.rates.length := by
  obtain ⟨p, hp, h⟩ := List.mem_flatMap.mp hm
  have eq := (List.mem_replicate.mp h).2
  simp only [Scheduler.valid, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at initial
  have bound := (List.getElem?_eq_some_iff.mp (initial.2 p hp)).choose
  rw [← eq] at bound
  clear initial
  induction fs generalizing steps s with
  | nil => simp at hf
  | cons x xs ih =>
    simp only [history, Bool.and_eq_true, decide_eq_true_eq] at ok
    obtain ⟨⟨⟨_, ⟨_, _, _, rates, _⟩⟩, _⟩, tail⟩ := ok
    rcases List.mem_cons.mp hf with rfl | mem
    · rwa [rates]
    · apply ih tail mem
      simp only [State.next, Scheduler.tick]
      split <;> simpa using bound

/-- A finite draw oracle, populated from the uninterrupted run *alone*.
A repeated (incoming CPU state, width) must return the same mask and
outgoing generator. The fallback is unreachable within the checked epoch. -/
def drawFrom (frames : List Observation) (g : Generator) (width : Nat) :=
  match frames.find? (fun f => decide (f.rngIn = g ∧ 5 * f.ids.length = width)) with
  | none => ([], g)
  | some f => (f.mask, f.rng)

def consistentDraws (frames : List Observation) : Bool :=
  frames.all fun f =>
    decide (drawFrom frames f.rngIn (5 * f.ids.length) = (f.mask, f.rng))

def referenceOK (t : Record) : Bool :=
  let ps := t.optimizer.saved
  !t.reference.isEmpty &&
  history (ps.flatMap Parameter.cells).length (ps.map (·.info.step)) t.saved t.reference &&
  consistentDraws t.reference

/-- Empirical evidence is checked independently of checkpointOK. -/
def measured (t : Record) : Bool :=
  let parameters := t.optimizer.saved
  let cells := (parameters.flatMap Parameter.cells).length
  let steps := parameters.map (·.info.step)
  referenceOK t && history cells steps t.restored t.resumed && decide (t.resumed = t.reference) &&
  Update.check t.updates

theorem recorded {t : Record} (ok : measured t = true) :
    t.resumed = t.reference ∧ t.reference ≠ [] := by
  simp only [measured, referenceOK, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true',
    List.isEmpty_eq_false_iff] at ok
  exact ⟨ok.1.2, ok.1.1.1.1.1⟩

theorem consistent_updates {t : Record} (ok : measured t = true) : Update.Consistent t.updates :=
  Update.check_iff.mp (Bool.and_eq_true_iff.mp ok).2

theorem update_coverage {t : Record} (ok : measured t = true) :
    t.updates.length = (t.reference.length + t.resumed.length) *
      (t.optimizer.saved.flatMap Parameter.cells).length := by
  simp only [measured, referenceOK, Bool.and_eq_true] at ok
  rw [Record.updates, List.length_append, Nat.add_mul, updates_length ok.1.1.1.1.2,
    updates_length ok.1.1.2]

/-- Per-batch checks and the final cursor imply exact suffix coverage even
when the final batch is short. -/
theorem history_exact {cells : Nat} {steps : List Nat} {s : State} {fs : List Observation}
    (ok : history cells steps s fs = true) :
    fs.flatMap Observation.ids = s.order.drop s.cursor := by
  induction fs generalizing s steps with
  | nil =>
    simp only [history, decide_eq_true_eq] at ok
    simp [ok]
  | cons f fs ih =>
    simp only [history, Bool.and_eq_true, decide_eq_true_eq] at ok
    have ids : f.ids = s.indices := ok.1.1.1.1.2.1
    have take : (s.order.drop s.cursor).take s.indices.length = s.indices := by
      simp [State.indices, List.take_eq_take_iff]
    rw [List.flatMap_cons, ids, ih ok.2]
    change s.indices ++ s.order.drop (s.cursor + s.indices.length) = _
    rw [← List.drop_drop]
    simpa only [take] using List.take_append_drop s.indices.length (s.order.drop s.cursor)

theorem coverage {t : Record} (ok : checkpointOK t = true) (obs : measured t = true) :
    t.resumed.flatMap Observation.ids = t.saved.order.drop t.saved.cursor ∧
    (t.resumed.flatMap Observation.ids).Nodup := by
  simp only [checkpointOK, State.valid, Bool.and_eq_true, decide_eq_true_eq] at ok
  simp only [measured, Bool.and_eq_true, decide_eq_true_eq] at obs
  have h := history_exact obs.1.1.2
  rw [ok.2] at h
  rw [h]
  exact ⟨rfl, (ok.1.2.1.1.nodup_iff.mpr List.nodup_range).sublist (List.drop_sublist _ _)⟩

/-- Batch indices and the Bernoulli retention mask. The data behind the
indices, model, dropout scaling, buffers and training mode must be shared. -/
structure Batch where
  ids : List Nat
  mask : List Nat

/-- Both executions use the same deterministic operations. draw consumes
the actual generator state and a scalar count. loss and gradient depend
on the batch and the whole current named parameter snapshot. -/
structure Engine where
  arithmetic : Arithmetic
  draw : Generator → Nat → List Nat × Generator
  loss : Batch → Snapshot → Nat
  gradient : Batch → Snapshot → Key → Nat → Nat

/-- Includes post-update optimizer state, not just an equality of losses. -/
structure Outcome where
  batch : Batch
  rates : List Nat
  rngIn : Generator
  loss : Nat
  gradient : Key → Nat → Nat
  parameters : Snapshot
  state : State

def setRate (s : Scheduler) (m : Metadata) : Metadata :=
  { m with options := { m.options with lr := s.rates[m.group]?.getD 0 } }

def denseStep (e : Engine) (b : Batch) (s : Scheduler) (ps : Snapshot) : Snapshot :=
  fun k => (advance e.arithmetic e.gradient b ps k).map fun p =>
    { p with info := setRate s p.info }

def localStep (e : Engine) (b : Batch) (s : Scheduler) (ps : Snapshot)
    (q : Loaded) : Loaded :=
  let next := advanceLoaded e.arithmetic e.gradient b ps q
  { next with info := setRate s next.info }

/-- This is the only read of the assembled view by the sharded computation
besides reporting the post-update snapshot. The update itself writes each
rank's original buffers using the reported offset for the gradient slice. -/
def assemble (qs : List Loaded) := lookup (qs.map Loaded.assemble)

def shardedStep (e : Engine) (b : Batch) (s : Scheduler) (qs : List Loaded) :=
  qs.map (localStep e b s (assemble qs))

def Packed (qs : List Loaded) : Prop := ∀ q ∈ qs, packed 0 q.shards = true

private theorem stillPacked {ss : List Shard} {start : Nat} (ok : packed start ss = true)
    (f : Nat → Cell → Cell) : packed start (ss.map (updateShard f)) = true := by
  induction ss generalizing start with
  | nil => rfl
  | cons x xs ih =>
    simp only [packed, Bool.and_eq_true] at ok
    simp only [List.map_cons, packed, Bool.and_eq_true]
    refine ⟨?_, ?_⟩
    · exact ⟨ok.1.1, by simpa [updateShard] using ok.1.2⟩
    · simpa only [updateShard, List.length_mapIdx] using ih ok.2

theorem preserve {qs : List Loaded} (ok : Packed qs) (e : Engine) (b : Batch) (s : Scheduler) :
    Packed (shardedStep e b s qs) := by
  intro y hy
  obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hy
  exact stillPacked (ok q hq) _

/-- No numerical domain restriction on *intermediate* arithmetic results is
needed to preserve the layout invariant. -/
theorem step_assemble {qs : List Loaded} (ok : Packed qs)
    (e : Engine) (b : Batch) (s : Scheduler) :
    assemble (shardedStep e b s qs) = denseStep e b s (assemble qs) := by
  funext k
  let selected := fun q : Loaded => decide (q.info.name = k)
  have pick : (qs.find? selected).map Loaded.assemble = assemble qs k := by
    rw [assemble, lookup, List.find?_map]
    rfl
  unfold shardedStep assemble
  rw [lookup, List.find?_map, List.find?_map]
  change ((qs.find? selected).map _).map Loaded.assemble = denseStep e b s (assemble qs) k
  cases hm : qs.find? selected with
  | none =>
    rw [hm] at pick
    simp [denseStep, advance, ← pick]
  | some q =>
    have yes := List.find?_some hm
    have hk : q.info.name = k := of_decide_eq_true yes
    have hp : assemble qs k = some q.assemble := by rw [← pick, hm]; rfl
    have layout := ok q (List.mem_of_find?_eq_some hm)
    simp only [denseStep, advance, hp, localStep, advanceLoaded, Loaded.assemble,
      Option.map_some, update_packed layout, Nat.zero_add, List.map_map,
      Function.comp_def, hk]
    simp only [assemble, updateShard, List.length_mapIdx]

/-- Stop at the end of the frozen permutation, even with excess fuel. The
same loop can run either the dense or the distributed representation. -/
def run {α : Type} (view : α → Snapshot) (update : Engine → Batch → Scheduler → α → α)
    (e : Engine) : Nat → State → α → List Outcome
  | 0, _, _ => []
  | fuel + 1, s, ps =>
    if s.indices.isEmpty then [] else
    let draw := e.draw s.rng (5 * s.indices.length)
    let batch := Batch.mk s.indices draw.1
    let after := s.next draw.2
    let next := update e batch after.schedule ps
    ⟨batch, s.schedule.rates, s.rng, e.loss batch (view ps),
      e.gradient batch (view ps), view next, after⟩ ::
      run view update e fuel after next

private theorem simulate (e : Engine) (fuel : Nat) (s : State) (qs : List Loaded)
    (ok : Packed qs) :
    run assemble shardedStep e fuel s qs =
      run id denseStep e fuel s (assemble qs) := by
  induction fuel generalizing s qs with
  | zero => rfl
  | succ fuel ih =>
    rw [run, run]
    split
    · rfl
    · simp only [ih _ _ (preserve ok _ _ _), step_assemble ok, id]

def distributed (t : Record) (e : Engine) (fuel : Nat) :=
  run assemble shardedStep e fuel t.restored t.optimizer.loaded

def uninterrupted (t : Record) (e : Engine) (fuel : Nat) :=
  run id denseStep e fuel t.saved (lookup t.optimizer.saved)

/-- Every active step has the same indices, mask, loss, full gradient,
named parameters and moments, next generator state, cursor and StepLR state.
This proof does not read or assume anything about the captured outputs. -/
theorem continuation {t : Record} (ok : checkpointOK t = true) (e : Engine) (fuel : Nat) :
    distributed t e fuel = uninterrupted t e fuel := by
  simp only [checkpointOK, Bool.and_eq_true, decide_eq_true_eq] at ok
  have layout : Packed t.optimizer.loaded := by
    intro q hq
    have wf := (checked_iff.mp ok.1.1).2.2.2.2.2.1 q hq
    exact (Bool.and_eq_true_iff.mp wf).2
  rw [distributed, uninterrupted, ok.2, simulate e fuel _ _ layout, assemble, by_name ok.1.1]

/-- All externally controlled inputs, and their post-step cursors. -/
structure Event where
  batch : Batch
  rates : List Nat
  nextRates : List Nat
  epoch : Nat
  calls : Nat
  cursor : Nat
  rngIn : Generator
  rng : Generator

def Observation.event (f : Observation) : Event :=
  ⟨⟨f.ids, f.mask⟩, f.rates, f.nextRates, f.epoch, f.calls, f.cursor, f.rngIn, f.rng⟩

def Outcome.event (o : Outcome) : Event :=
  let s := o.state
  ⟨o.batch, o.rates, s.schedule.rates, s.schedule.epoch, s.schedule.calls, s.cursor, o.rngIn, s.rng⟩

/-- Chronology plus faithful external generator observations suffice to
recover each batch, independent of any loss or optimizer output. -/
theorem events {α : Type} {cells : Nat} {steps : List Nat} {s : State} {fs : List Observation}
    (view : α → Snapshot) (update : Engine → Batch → Scheduler → α → α)
    (e : Engine) (n : Nat) (ps : α) (ok : history cells steps s fs = true)
    (draws : ∀ f ∈ fs, e.draw f.rngIn (5 * f.ids.length) = (f.mask, f.rng)) :
    (run view update e n s ps).map Outcome.event = (fs.take n).map Observation.event := by
  induction n generalizing steps s fs ps with
  | zero => simp [run]
  | succ n ih =>
    cases fs with
    | nil =>
      simp only [history, decide_eq_true_eq] at ok
      simp [run, State.indices, ok]
    | cons f fs =>
      simp only [history, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at ok
      obtain ⟨⟨⟨⟨⟨nonempty, ⟨ids, _⟩⟩, _⟩, ⟨_, _, _, rate, post, epoch, calls,
        cursor, rng, _⟩⟩, _⟩, tail⟩ := ok
      have draw := draws f (by simp)
      rw [ids, rng] at draw
      simp only [run, nonempty, Bool.false_eq_true, ↓reduceIte, draw, List.take_succ_cons,
        List.map_cons, List.cons.injEq]
      refine ⟨?_, ih _ tail (fun x hx => draws x (List.mem_cons_of_mem _ hx))⟩
      simp only [Observation.event, Outcome.event, ids, rate, post, epoch, calls, cursor, rng]
      rfl

/-- Replace only the external generator by the checked draw table. This
derives exact resumed control flow from the reference branch even if the
resumed measurements are unavailable. The arithmetic remains arbitrary. -/
def replay (t : Record) (e : Engine) : Engine :=
  { e with draw := drawFrom t.reference }

theorem replay_events {t : Record} (ok : checkpointOK t = true) (base : referenceOK t = true)
    (e : Engine) (fuel : Nat) :
    (distributed t (replay t e) fuel).map Outcome.event =
      (t.reference.take fuel).map Observation.event := by
  simp only [referenceOK, consistentDraws, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at base
  rw [continuation ok]
  exact events id denseStep (replay t e) fuel _ base.1.2 base.2

/-- A faulty restore can have two individually valid histories. Both must
be compatible with one deterministic generator on the union of visited keys. -/
def coherent (t : Record) : Bool :=
  let ps := t.optimizer.saved
  let valid := fun s fs =>
    State.valid s ps &&
    history (ps.flatMap Parameter.cells).length (ps.map (·.info.step)) s fs
  valid t.saved t.reference && valid t.restored t.resumed &&
    consistentDraws (t.reference ++ t.resumed) && Update.check t.updates

def jointReplay (t : Record) (e : Engine) : Engine :=
  { e with draw := drawFrom (t.reference ++ t.resumed) }

/-- Only inspect batch IDs, the observed dropout mask and the next rates.
No loss, gradient, weight or accumulator differences are required. -/
def firstSignal (frames : List Observation) :=
  ((frames.take 1).map Observation.event).map fun ev =>
    (ev.batch.ids, ev.batch.mask, ev.nextRates)

/-- An empirically compatible draw oracle distinguishes the two modeled
executions, regardless of which arithmetic and gradient the backend uses. -/
theorem distinguish {t : Record} (ok : coherent t = true)
    (diff : firstSignal t.resumed ≠ firstSignal t.reference) (e : Engine) :
    distributed t (jointReplay t e) 1 ≠ uninterrupted t (jointReplay t e) 1 := by
  simp only [coherent, consistentDraws, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at ok
  replace ok := ok.1
  have recordedLeft := events assemble shardedStep (jointReplay t e) 1 t.optimizer.loaded ok.1.2.2
    (fun f hf => ok.2 f (List.mem_append_right _ hf))
  have recordedRight := events id denseStep (jointReplay t e) 1 (lookup t.optimizer.saved) ok.1.1.2
    (fun f hf => ok.2 f (List.mem_append_left _ hf))
  intro eq
  unfold distributed uninterrupted at eq
  rw [eq, recordedRight] at recordedLeft
  exact diff (by unfold firstSignal; rw [recordedLeft])

end Reshard.Continuation
