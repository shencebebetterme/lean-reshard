import Reshard.Requests
import Reshard.RowMajor

/-!
Connect load-time geometry to observations from dense safetensors. The bit
patterns are natural numbers, including sign and NaN payload bits. Neither
the checker nor the theorem needs floating-point arithmetic.
-/
namespace Reshard.Dense

/-- Files are in little-endian order. `Source.inBounds` below justifies each access. -/
def wordLE (bytes : ByteArray) (base : Nat) : Nat → Nat
  | 0 => 0
  | width + 1 => (bytes[base]?.getD 0).toNat + 256 * wordLE bytes (base + 1) width

/-- Extracting any byte from a bounded decoded word returns the actual source byte. -/
theorem wordLE_byte {bytes : ByteArray} {base width i : Nat}
    (fit : base + width ≤ bytes.size) (hi : i < width) :
    wordLE bytes base width / 256 ^ i % 256 = bytes[base + i].toNat := by
  induction width generalizing base i with
  | zero => omega
  | succ width ih =>
    have hbase : base < bytes.size := by omega
    have small : bytes[base].toNat < 256 := UInt8.toNat_lt _
    rw [wordLE, getElem?_pos bytes base hbase, Option.getD_some]
    cases i with
    | zero =>
      rw [Nat.pow_zero, Nat.div_one, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt small]
      simp
    | succ i =>
      rw [Nat.pow_succ', ← Nat.div_div_eq_div_mul, Nat.add_mul_div_left _ _ (by decide),
        Nat.div_eq_of_lt small, Nat.zero_add, ih (by omega) (by omega)]
      simp [Nat.add_assoc, Nat.add_comm 1]

/-- One normalized tensor descriptor. Both offsets are absolute file offsets. -/
structure Source (n : Nat) where
  name : String
  shape : Point n
  file : String
  dtype : String
  width : Nat
  start : Nat
  stop : Nat
  bytes : ByteArray

inductive Placement (n : Nat) where
  | replicate
  | shard (axis : Fin n)
  deriving DecidableEq, Repr

structure Sample (n : Nat) where
  process : Nat
  file : String
  dtype : String
  dest : Chunk n
  items : List (Item n)
  bits : Array Nat

variable {n : Nat}

def Source.valid (src : Source n) : Bool :=
  decide (0 < src.width ∧ src.start + src.shape.toList.prod * src.width = src.stop ∧
    src.stop ≤ src.bytes.size)

def Source.addr (src : Source n) (p : Point n) : Nat :=
  src.start + RowMajor.number src.shape p * src.width

def Source.word (src : Source n) (p : Point n) : Nat :=
  wordLE src.bytes (src.addr p) src.width

/-- A complete word fits in the tensor's half-open file extent. -/
theorem Source.inBounds {src : Source n} (h : src.valid = true) {p : Point n}
    (hp : Inside src.shape p) :
    0 < src.width ∧ src.start ≤ src.addr p ∧ src.addr p + src.width ≤ src.stop ∧
      src.stop ≤ src.bytes.size := by
  unfold Source.valid at h
  obtain ⟨pos, span, bound⟩ := of_decide_eq_true h
  have next := Nat.mul_le_mul_right src.width (Nat.succ_le_of_lt (RowMajor.number_spec hp).1)
  rw [Nat.succ_mul] at next
  unfold Source.addr
  omega

def Sample.rank (s : Sample n) : Rank n := ⟨[s.dest], s.items⟩

/-- A one-dimensional PyTorch device mesh. The last chunk may be shorter.
Zero-length local shards are deliberately rejected by `checkRequests`. -/
def placed (name : String) (shape : Point n) (placement : Placement n)
    (world process : Nat) : Chunk n :=
  match placement with
  | .replicate => whole name shape
  | .shard i =>
    let width := (shape[i] + world - 1) / world
    let base := process * width
    let off := (Vector.replicate n 0).set i.val base
    ⟨⟨name, off, 0⟩, shape.set i.val (min width (shape[i] - base))⟩

def simulated (src : Source n) (s : Sample n) (q : Point n) :=
  execute s.items (fun _ => src.word) (fun _ _ => 0) s.dest.key q

/-- Replay every local word through the same functional execution model. -/
def observed (src : Source n) (s : Sample n) : Bool :=
  s.bits.size == s.dest.sizes.toList.prod &&
    (List.range s.bits.size).all (fun i =>
      s.bits[i]? == some (simulated src s (RowMajor.position s.dest.sizes i)))

def routed (src : Source n) (placement : Placement n) (world : Nat) (s : Sample n) : Bool :=
  s.file == src.file && s.dtype == src.dtype &&
    decide (s.dest = placed src.name src.shape placement world s.process)

def coverage (shape : Point n) (placement : Placement n) (samples : List (Sample n)) : Bool :=
  match placement with
  | .replicate => true
  | .shard _ => layoutOK shape (samples.map Sample.dest)

def verify (src : Source n) (placement : Placement n) (world : Nat)
    (samples : List (Sample n)) : Bool :=
  src.valid && decide (world > 0) && samples.map Sample.process == List.range world &&
    samples.all (routed src placement world) &&
    checkRequests src.shape [whole src.name src.shape] (samples.map Sample.rank) &&
    coverage src.shape placement samples && samples.all (observed src)

variable {src : Source n} {placement : Placement n} {world : Nat} {samples : List (Sample n)}

theorem verify_iff :
    verify src placement world samples = true ↔
      src.valid = true ∧ world > 0 ∧ samples.map Sample.process = List.range world ∧
      (∀ s ∈ samples, routed src placement world s = true) ∧
      checkRequests src.shape [whole src.name src.shape] (samples.map Sample.rank) = true ∧
      coverage src.shape placement samples = true ∧
      (∀ s ∈ samples, observed src s = true) := by
  simp only [verify, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true, and_assoc]

/-- The requested placement is fixed before looking at the reported output bits. -/
theorem verify_route (ok : verify src placement world samples = true)
    {s : Sample n} (hs : s ∈ samples) :
    s.file = src.file ∧ s.dtype = src.dtype ∧
    s.dest = placed src.name src.shape placement world s.process := by
  have route := (verify_iff.mp ok).2.2.2.1 s hs
  simpa [routed, and_assoc] using route

theorem verify_shards {i : Fin n} (ok : verify src (.shard i) world samples = true) :
    Partition src.shape (samples.map Sample.dest) :=
  (layoutOK_iff _ _).mp (verify_iff.mp ok).2.2.2.2.2.1

/-- Every process has a checked record, including all replicas. -/
theorem verify_process (ok : verify src placement world samples = true)
    (i : Fin world) : ∃ s ∈ samples, s.process = i.val := by
  apply List.mem_map.mp
  rw [(verify_iff.mp ok).2.2.1]
  exact List.mem_range.mpr i.isLt

/-- The actual executable check ties every reported local bit pattern to
the correct bounded word of the source file. -/
theorem verify_cell (ok : verify src placement world samples = true)
    {s : Sample n} (hs : s ∈ samples) {q : Point n} (hq : Inside s.dest.sizes q) :
    let p := add s.dest.key.offset q
    s.bits[RowMajor.number s.dest.sizes q]? = some (wordLE src.bytes (src.addr p) src.width) ∧
    0 < src.width ∧ src.start ≤ src.addr p ∧ src.addr p + src.width ≤ src.stop ∧
    src.stop ≤ src.bytes.size := by
  obtain ⟨valid, _, _, _, req, _, values⟩ := verify_iff.mp ok
  have member : s.rank ∈ samples.map Sample.rank := List.mem_map.mpr ⟨s, hs, rfl⟩
  have covered := (((checkRequests_iff _ _ _).mp req).2 s.rank member).1 s.dest
    (List.mem_singleton.mpr rfl)
  have addr := Source.inBounds valid (Chunk.inside covered (target_covers hq))
  have model := checkRequests_single req src.word (fun _ _ => 0) s.rank member s.dest
    (List.mem_singleton.mpr rfl) q hq
  change simulated src s q = src.word (add s.dest.key.offset q) at model
  have bits := values s hs
  simp only [observed, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at bits
  obtain ⟨lt, roundtrip⟩ := RowMajor.number_spec hq
  have value := bits.2 _ (show RowMajor.number s.dest.sizes q < s.bits.size by rw [bits.1]; exact lt)
  rw [roundtrip, model] at value
  exact ⟨value, addr⟩

/-- A local observation resolves to a concrete file byte. The in-bounds proof
also rules out the default-value branch of the little-endian decoder. -/
theorem verify_byte (ok : verify src placement world samples = true)
    {s : Sample n} (hs : s ∈ samples) {q : Point n} (hq : Inside s.dest.sizes q)
    (j : Fin src.width) :
    let p := add s.dest.key.offset q
    ∃ word, s.bits[RowMajor.number s.dest.sizes q]? = some word ∧
      ∃ _ : src.addr p + j.val < src.bytes.size,
        word / 256 ^ j.val % 256 = src.bytes[src.addr p + j.val].toNat := by
  obtain ⟨value, _, _, fit, bound⟩ := verify_cell ok hs hq
  exact ⟨_, value, by omega, wordLE_byte (Nat.le_trans fit bound) j.isLt⟩

/-- All observed replicas agree bit-for-bit, even for signed zeros. -/
theorem verify_replicas (ok : verify src .replicate world samples = true)
    {s t : Sample n} (hs : s ∈ samples) (ht : t ∈ samples)
    {q : Point n} (hq : Inside src.shape q) :
    s.bits[RowMajor.number src.shape q]? = t.bits[RowMajor.number src.shape q]? := by
  have ls := (verify_route ok hs).2.2
  have lt := (verify_route ok ht).2.2
  have a := (verify_cell ok hs (q := q) (by rw [ls]; exact hq)).1
  have b := (verify_cell ok ht (q := q) (by rw [lt]; exact hq)).1
  rw [ls] at a
  rw [lt] at b
  exact a.trans b.symm

end Reshard.Dense
