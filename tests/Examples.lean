import Reshard

open Reshard

namespace Examples
set_option maxHeartbeats 1000000

def shard (off len : Nat) : Chunk 1 := ⟨⟨"w", #v[off], 0⟩, #v[len]⟩

def source := shard 0 4
def left := shard 0 2
def right := shard 2 2

def good := planRanks [source] [[left], [right]]
example : checkRanks #v[4] [source] good = true := by decide +kernel

example : badCell? #v[4] [shard 0 2, shard 3 1] = some #v[2] := by decide +kernel
example : badCell? #v[4] [shard 0 3, shard 2 2] = some #v[2] := by decide +kernel

-- Matching total volume hides an overlap at cell 1 and a gap at cell 3.
example : layoutOK #v[4] [shard 0 2, shard 1 2] = false := by decide +kernel

-- This matches examples/shifted.json. The right rank repeats the source prefix.
def shifted := { intersection source right with storage_offsets := #v[0] }
def broken : List (Rank 1) :=
  [⟨[left], [intersection source left]⟩, ⟨[right], [shifted]⟩]

example : checkRanks #v[4] [source] broken = false := by decide +kernel

-- The broken reads still write to every cell exactly once.
example : ∀ i : Fin 4, (writing (reads broken) #v[i.val]).length = 1 := by decide +kernel

-- Both reads remain in bounds, but logical cell 3 receives value 1.
example : shifted.storage_offsets[0] + shifted.lengths[0] ≤ source.sizes[0] ∧
    execute [shifted] (fun _ q => q[0]) (fun _ _ => 99) right.key #v[1] = 1 ∧
    execute [intersection source right] (fun _ q => q[0]) (fun _ _ => 99) right.key #v[1] = 3 := by
  decide +kernel

-- Flattening the ranks alone cannot detect this swap.
def swapped : List (Rank 1) :=
  [⟨[left], [intersection source right]⟩, ⟨[right], [intersection source left]⟩]

example : checkPlan #v[4] [source] (targets swapped) (reads swapped) = true ∧
    checkRanks #v[4] [source] swapped = false := by decide +kernel

-- A rank may own no chunks. The rank-zero scalar still has one cell.
def scalar : Chunk 0 := ⟨⟨"step", #v[], 0⟩, #v[]⟩
example : checkRanks #v[] [scalar] (planRanks [scalar] [[], [scalar]]) = true := by decide +kernel

-- Resharding a trillion-element axis only examines the relevant boundaries.
example : layoutOK #v[1000000000000] [shard 0 1, shard 1 999999999999] = true := by decide +kernel

end Examples
