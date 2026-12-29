import Reshard.Distributed

/-!
Restore a subset or several replicas. A write is addressed by **rank, local
chunk key and local coordinate**. Distinct buffers can legitimately represent
overlapping regions of one global tensor. Each requested cell still needs
exactly one source. The saved layout must cover the global tensor once.
-/
namespace Reshard

variable {n : Nat} {α : Type}

def whole (fqn : String) (shape : Point n) : Chunk n :=
  ⟨⟨fqn, Vector.replicate n 0, 0⟩, shape⟩

def checkRequests (shape : Point n) (saved : List (Chunk n)) (ranks : List (Rank n)) : Bool :=
  layoutOK shape saved && ranks.all fun r =>
    (r.chunks.all fun d => decide (d.Fits shape)) &&
    decide (r.chunks.map Chunk.key).Nodup &&
    decide (r.items.Perm (plan saved r.chunks))

theorem checkRequests_iff (shape : Point n) (saved : List (Chunk n)) (ranks : List (Rank n)) :
    checkRequests shape saved ranks = true ↔
      Partition shape saved ∧ ∀ r ∈ ranks,
        (∀ d ∈ r.chunks, d.Fits shape) ∧ (r.chunks.map Chunk.key).Nodup ∧
        r.items.Perm (plan saved r.chunks) := by
  simp [checkRequests, layoutOK_iff, List.all_eq_true, and_assoc]

/-- Restrict a trace to the reads into a single named destination buffer. -/
def addressed (key : Index n) (items : List (Item n)) :=
  items.filter fun a => decide (a.dest_index = key)

private theorem one_buffer {ds : List (Chunk n)} {d : Chunk n}
    (unique : (ds.map Chunk.key).Nodup) (hd : d ∈ ds) :
    (ds.filter fun c => decide (c.key = d.key)) = [d] := by
  induction ds with
  | nil => contradiction
  | cons a rest ih =>
    rw [List.map_cons, List.nodup_cons] at unique
    rcases List.mem_cons.mp hd with rfl | hr
    · rw [List.filter_cons, ite_eq_left (by simp)]
      have h : (rest.filter fun c => decide (c.key = d.key)) = [] := by
        apply List.filter_eq_nil_iff.mpr
        intro c hc he
        exact unique.1 (List.mem_map.mpr ⟨c, hc, of_decide_eq_true he⟩)
      rw [h]
    · have ne : a.key ≠ d.key := fun eq =>
        unique.1 (List.mem_map.mpr ⟨d, hr, eq.symm⟩)
      rw [List.filter_cons]
      simpa [ne] using ih unique.2 hr

private theorem addressed_plan (key : Index n) (saved ds : List (Chunk n)) :
    addressed key (plan saved ds) =
      plan saved (ds.filter fun c => decide (c.key = key)) := by
  induction ds with
  | nil => rfl
  | cons d ds ih =>
    have one : addressed key (readsFor saved d) =
        if d.key = key then readsFor saved d else [] := by
      unfold addressed readsFor
      rw [List.filter_map]
      by_cases h : d.key = key <;> simp [Function.comp_def, intersection, h]
    change addressed key (readsFor saved d ++ plan saved ds) = _
    rw [show addressed key (readsFor saved d ++ plan saved ds) =
        addressed key (readsFor saved d) ++ addressed key (plan saved ds)
        from List.filter_append _ _, one, ih]
    by_cases h : d.key = key <;> simp [plan, h]

private theorem execute_addressed (items : List (Item n)) (source initial : Buffers n α)
    (k : Index n) (q : Point n) :
    execute items source initial k q = execute (addressed k items) source initial k q := by
  unfold execute addressed
  rw [List.foldl_filter]
  dsimp only
  congr 1
  funext x r
  by_cases h : r.dest_index = k <;> simp [h]

variable {shape : Point n} {saved : List (Chunk n)} {ranks : List (Rank n)}

/-- Exactly one writer at this rank and chunk, even for replicated global coordinates. -/
theorem checkRequests_writer (ok : checkRequests shape saved ranks = true)
    {r : Rank n} (hr : r ∈ ranks) {d : Chunk n} (hd : d ∈ r.chunks)
    {q : Point n} (hq : Inside d.sizes q) :
    let p := add d.key.offset q
    ∃ s ∈ saved, s.Covers p ∧
      writing (addressed d.key r.items) p = [intersection s d] := by
  obtain ⟨src, localPlans⟩ := (checkRequests_iff _ _ _).mp ok
  obtain ⟨fit, unique, perm⟩ := localPlans r hr
  have hit := target_covers hq
  obtain ⟨s, so, sm, sh⟩ := src.owner (Chunk.inside (fit d hd) hit)
  let p := add d.key.offset q
  have sub : (addressed d.key r.items).Perm (addressed d.key (plan saved r.chunks)) :=
    perm.filter (fun a : Item n => decide (a.dest_index = d.key))
  rw [addressed_plan, one_buffer unique hd] at sub
  have eq : (writing (addressed d.key r.items) p).Perm (writing (plan saved [d]) p) :=
    sub.filter (fun a : Item n => decide (a.Writes p))
  have own : owners [d] p = [d] := by simp [owners, decide_eq_true (show d.Covers p from hit)]
  rw [writing_plan, so, own] at eq
  exact ⟨s, sm, sh, List.perm_singleton.mp eq⟩

/-- Every requested buffer can be loaded locally, with no global cover requirement
on the destinations. Unspecified cells are outside the restore obligation. -/
theorem checkRequests_reassembles (ok : checkRequests shape saved ranks = true)
    {source : Buffers n α} {tensor : Point n → α}
    (hs : Represents saved source tensor) (initial : Buffers n α)
    (r : Rank n) (hr : r ∈ ranks) :
    Represents r.chunks (execute r.items source initial) tensor := by
  intro d hd q hq
  obtain ⟨s, sm, sh, single⟩ := checkRequests_writer ok hr hd hq
  let p := add d.key.offset q
  have hit := (intersection_writes_iff s d p).mpr ⟨sh, target_covers hq⟩
  have same : writing (addressed d.key r.items) p = writing [intersection s d] p := by
    rw [single]
    simp [writing, decide_eq_true hit]
  rw [execute_addressed, execute_eq_of_writing_eq (k := d.key) (q := q) source initial same]
  obtain ⟨is, _, es, _⟩ := intersection_coordinates hit
  have value := hs s sm _ is
  change add s.key.offset ((intersection s d).sourceAt p) = p at es
  rw [es] at value
  unfold execute
  rw [List.foldl_cons, List.foldl_nil]
  exact (ite_eq_left (show (intersection s d).dest_index = d.key ∧
    (intersection s d).Writes p from ⟨rfl, hit⟩)).trans value

/-- A dense named tensor stored in one file is its own source buffer. -/
theorem checkRequests_single {fqn : String}
    (ok : checkRequests shape [whole fqn shape] ranks = true)
    (tensor : Point n → α) (initial : Buffers n α) (r : Rank n) (hr : r ∈ ranks) :
    Represents r.chunks (execute r.items (fun _ => tensor) initial) tensor := by
  apply checkRequests_reassembles ok _ initial r hr
  intro c hc q _
  rw [List.mem_singleton] at hc
  subst c
  apply congrArg tensor
  exact Vector.ext (fun i hi => by simp [whole, add])

/-- Two different rank-local addresses for one cell agree, even if their
initial destinations differed and the copies were scheduled differently. -/
theorem checkRequests_replicas (ok : checkRequests shape saved ranks = true)
    {source : Buffers n α} {tensor : Point n → α}
    (hs : Represents saved source tensor) (beforeA beforeB : Buffers n α)
    {a b : Rank n} (ha : a ∈ ranks) (hb : b ∈ ranks)
    {da db : Chunk n} (hda : da ∈ a.chunks) (hdb : db ∈ b.chunks)
    {qa qb : Point n} (hqa : Inside da.sizes qa) (hqb : Inside db.sizes qb)
    (same : add da.key.offset qa = add db.key.offset qb) :
    execute a.items source beforeA da.key qa = execute b.items source beforeB db.key qb := by
  rw [checkRequests_reassembles ok hs beforeA a ha da hda qa hqa,
    checkRequests_reassembles ok hs beforeB b hb db hdb qb hqb, same]

/-- Asking for a subset leaves every other destination buffer untouched. -/
theorem checkRequests_untouched (ok : checkRequests shape saved ranks = true)
    {r : Rank n} (hr : r ∈ ranks) {k : Index n} (hk : k ∉ r.chunks.map Chunk.key)
    (source initial : Buffers n α) (q : Point n) :
    execute r.items source initial k q = initial k q := by
  have perm := (((checkRequests_iff _ _ _).mp ok).2 r hr).2.2
  have empty : addressed k r.items = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro item hm eq
    obtain ⟨d, hd, _, _, _, rfl⟩ := mem_plan.mp (perm.mem_iff.mp hm)
    exact hk (List.mem_map.mpr ⟨d, hd, of_decide_eq_true eq⟩)
  rw [execute_addressed, empty]
  rfl

end Reshard
