import Reshard

/-! Exact destination semantics when global target ownership is intentionally many-to-one. -/
open Reshard Reshard.Dense

namespace RequestsExamples
set_option maxHeartbeats 2000000

def chunk (offset count : Nat) (index : Nat := 0) : Chunk 1 :=
  ⟨⟨"v", #v[offset], index⟩, #v[count]⟩

def saved := [chunk 0 3, chunk 3 3 1]
def middle := chunk 1 4
def overlap := chunk 2 2 1
def requests := planRanks saved [[middle, overlap], [middle], []]

-- The global ends are intentionally omitted. Multiple distinct buffers own the middle cells.
example : checkRanks #v[6] saved requests = false ∧ checkRequests #v[6] saved requests = true := by
  decide +kernel

-- A repeated key inside one rank would alias one physical target.
example : checkRequests #v[6] saved (planRanks saved [[middle, middle]]) = false := by
  decide +kernel

example : checkRequests #v[6] saved (planRanks saved [[chunk 4 3]]) = false := by decide +kernel

example : checkRequests #v[6] [chunk 0 5] (planRanks [chunk 0 5] [[middle]]) = false := by
  decide +kernel

def src : Source 1 :=
  ⟨"v", #v[2], "part", "I16", 2, 1, 5, ByteArray.mk #[255, 52, 18, 254, 255]⟩

def tensor := whole "v" #v[2]
def observation (rank : Nat) : Sample 1 :=
  ⟨rank, "part", "I16", tensor, [intersection tensor tensor], #[0x1234, 0xfffe]⟩

example : verify src .replicate 2 [observation 0, observation 1] = true := by decide +kernel
example : verify src .replicate 2 [observation 0, observation 0] = false := by decide +kernel
example : verify src .replicate 2
    [observation 0, {observation 1 with bits := #[0x1234, 0xffff]}] = false := by decide +kernel

example : matchIndex [("v","a"), ("w","b")] [("w","b"), ("v","a")] = true := by decide +kernel
example : matchIndex [("v","a"), ("v","b")] [("v","b"), ("v","a")] = false := by decide +kernel
example : packed 5 1 [(1, 3), (2, 5)] = false := by decide +kernel
example : packed 5 1 [(1, 2), (3, 5)] = false := by decide +kernel
example : packed 5 1 [(1, 2), (2, 5)] = true := by decide +kernel

end RequestsExamples
