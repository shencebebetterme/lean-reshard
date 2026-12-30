# Lean Checkpoint Resharding

Verify tensor copies across shards and compare a restored PyTorch training run with uninterrupted training.

[中文](README.zh-CN.md) · [Training replay](docs/continuation.md) · [HF shard restore](docs/hugging-face.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

> **The AdamW state matched. One extra call to `torch.rand(1)` after restore changed all 17 weights at the next update.**

When resuming training on a new shard layout, use the [continuation checker](scripts/continuation.py)
to compare the sampler, CPU generator and StepLR scheduler alongside the
named optimizer state. It reports the first step where the recorded weights
differ from uninterrupted training.

## Find the first divergent update

Run from the repository root with Lean 4.35.0 via Elan and Python 3.10+.
The saved CPU captures replay offline with Lean and the Python standard library.

```sh
lake build
python3 -S scripts/continuation.py examples/continuation/replay.json

# Counterexample, expected exit 1
python3 -S scripts/continuation.py examples/continuation/rng-drift.json
```

| Restore | `optimizer_valid` | `first_weight_mismatch` | Exit |
|---|---|---|---:|
| [Full checkpoint](examples/continuation/replay.json) | `true` | `null` | 0 |
| [One extra draw](examples/continuation/rng-drift.json) | `true` | `1` | 1 |

The second report says `CPU RNG state mismatch`. Check for random draws
between `torch.set_rng_state` and the first dropout call. In this
[PyTorch capture](scripts/continuation_capture.py), both branches used
batch `[5,4,0]` and the same learning rates, yet 10 of 15 mask bits changed.
The generated theorem `ContinuationReplay.diverged` proves that the two
recorded weight vectors differ at step 1. The counts come from the capture.

<details>
<summary>Where to look when the AdamW check passes</summary>

This decision tree covers the [recorded faults](examples/continuation) in this experiment.
Check the first difference against uninterrupted training.

```mermaid
flowchart TD
    S["First weight mismatch"] -->|Step 1| B{"Same sample order?"}
    S -->|Step 2| L["Check StepLR and both rates"]
    B -->|No| C["Check the sampler cursor"]
    B -->|Yes| G["Check CPU RNG before dropout"]
```

</details>

[Lean execution model](Reshard/Continuation.lean) · [Replay a proof](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-resharding)

## What the kernel establishes

The [resharding planner](Reshard/Distributed.lean) checks rectangular
tensor copies such as this [captured plan](examples/dcp.json) from
[PyTorch Distributed Checkpoint (DCP)](https://docs.pytorch.org/docs/2.10/distributed.checkpoint.html).
For tensors of any rank, a successful full-plan check gives one writer per
global cell and the correct value at every rank-local destination.

| Question | Entry point |
|---|---|
| Does the copy describe exactly the intersection? | [`intersection_writes_iff`, `intersection_coordinates`](Reshard/Geometry.lean) prove both local addresses are in bounds and map back to the same global point. |
| Is every point owned exactly once? | [`layoutOK_iff`, `badCell_witness`](Reshard/Layout.lean) prove the endpoint-grid check is necessary and sufficient for a partition, including nonempty chunks within bounds. A reported bad point really is a gap or overlap. |
| Can data be duplicated or written outside the tensor? | [`Valid.exactly_once`, `Valid.no_writer_outside`, `Valid.read_safe`](Reshard/Plan.lean) count occurrences, including duplicate records. |
| Will each rank reconstruct its assigned data? | [`planRanks_checked`, `checkRanks_local_reassembles`](Reshard/Distributed.lean) cover plan generation and independent per-rank execution, in any allowed order. |
| Does an intermediate layout change the result? | [`via_intermediate`](Reshard/Execute.lean) proves the two-step and direct executions agree at every in-bounds destination address. |
| Do dense chunk coordinates round-trip? | [`number_spec`, `position_spec`](Reshard/RowMajor.lean) prove both directions of the row-major conversion. |

The layout check samples zero and all in-range start and end coordinates
on each axis. Rounding any cell down to the nearest such endpoint on each
axis preserves its complete list of owners. This keeps a trillion-element
axis practical with a few shards. The product of distinct endpoint counts
can still be large in high dimensions.

## Can a real load succeed with the wrong shard index?

Yes. In the [live CPU test](tests/hf_integration.py), swapping two filenames
in the Hub index left every DCP output bit unchanged. The pinned
[PyTorch reader](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/hf_storage.py)
discovers weights by scanning the shard files. Lean checks the declared
index, actual headers, and each process's observed route together.

```sh
lake build reshard
bin=.lake/build/bin/reshard
trace=examples/hf/restore.json
index=examples/hf/model.safetensors.index.json
"$bin" restore "$trace" "$index"
"$bin" emit-restore "$trace" "$index" norm.weight | lake env lean --stdin
"$bin" restore "$trace" examples/hf/swapped.index.json   # expected exit 1
"$bin" requests examples/requests.json
```

[Hugging Face Hub exported five tensors](scripts/hf_capture.py) in three
tiny safetensors files. Three DCP processes restored a BF16 column shard,
an F16 row shard and an F32 replica each. The 75 selected elements produced
**85 local words**, including the replicated values. The [byte theorem](Reshard/Dense.lean)
links each observed byte to an in-bounds location in the source file. The
[offline tests](tests/test_restore.py) change each of 160 distinct selected
bytes independently and verify the reported word address.

For arbitrary partial or replicated destination layouts, `requests` checks
one write per requested buffer cell. [The proof](Reshard/Requests.lean)
also shows that unrequested buffers remain unchanged. Use `check` when the
targets must form an exact global partition.

[Restore guide, version pins and limits](docs/hugging-face.md) ·
[Reproduce with your own small checkpoint](docs/hugging-face.md#capture-a-local-checkpoint).
**An emitted restore certificate embeds the complete selected shard**,
including any other weights in the same file.

## Does training resume with the right optimizer state?

Two same-shaped weights can load correctly while AdamW silently swaps their
moments. In the [positional restore](examples/optimizer/positional.json),
`right` inherits `left`'s state. The next update changes both weights relative
to uninterrupted training. The [named DCP restore](examples/optimizer/adam.json)
preserves the update even with that order reversed.

```sh
lake build resume
bin=.lake/build/bin/resume
trace=examples/optimizer/adam.json
"$bin" check "$trace"
"$bin" check examples/optimizer/positional.json  # expected exit 1
"$bin" emit-lean "$trace" > .lake/adam.lean
python3 scripts/verify_optimizer.py "$trace" .lake/adam.lean
scripts/check_optimizer.sh
PYTHON=.venv/bin/python scripts/check_optimizer.sh --torch  # requirements-torch.txt
```

**What the capture observes.** The [CPU test](scripts/optimizer_capture.py)
trains four parameters in two groups with autograd, including one late start.
It checks that every model parameter occurs exactly once, that groups and
slots are complete and that DCP `get_optimizer_state_dict` agrees with the
live optimizer. Both pinned loaders retain the input CPU tensors. The test
tracks the Python objects for each copied step, first moment and second
moment back to its source parameter. It rejects ambiguous, mixed or unknown
origins. [Swapping equal-valued states](tests/optimizer_integration.py)
still fails the identity check even though the next weights agree.

Across [six orders of three equal-shaped parameters](examples/optimizer/differential.json),
DCP `set_optimizer_state_dict` preserves the fourth step bit for bit. With
`Optimizer.load_state_dict`, only the original order does so. The checker
rejects all five divergent cases. For each of the 12 restores, two additional
AdamW instances take separate steps on CPU `tensor_split` slices using the
corresponding dense autograd gradient slices. Their reassembled weights,
moments, options and steps agree with the dense **restored** optimizer in
every case. A shifted gradient slice breaks that comparison.

**What the kernel proves.** For accepted typed records,
[`by_name` and `local_cell`](Reshard/Optimizer.lean) recover the saved state
by fully qualified name (FQN) and by rank-local index. `next_step` follows
from named state equality. `next_sharded` proves that updating individual
shards at their reported offsets and then assembling them gives the entire
uninterrupted named snapshot, including both moments, step and target map.
The proof uses packed offsets, bias correction and decoupled weight decay.
It assumes matching inputs, RNG, buffers, training mode, a deterministic
gradient function on the whole named snapshot, the same scalar arithmetic
and a dense gradient for every parameter.

**Scope of `adamw-f32-v1` (L5 for the exported record).** The two logical ranks execute in
one process. Distributed optimizer I/O, PyTorch kernel rounding, aliasing,
mixed precision, AMSGrad, scheduler state and RNG restoration are outside
the proof. The capture, stable FQNs, complete export, attribution and intended
layout remain trusted. Omitting the same parameter from both lists can
produce a valid record about a smaller model. Keep a trusted original export.

**Verify the input and certificate together.** The [verifier](scripts/verify_optimizer.py)
independently decodes the JSON and compares its full numeric structure with
the regenerated Lean literal. It also checks the exact input bytes stored
as hex in a comment. Even appending a newline to the JSON invalidates the
old certificate. Only locally regenerated source goes to Lean. The optional
certificate file is compared as bytes and never executed. Omit that argument
to generate and replay in memory. The kernel checks the typed record.
The byte comparison, JSON adapters and generator run outside the kernel.
**A certificate exposes the entire input**, including weights and moments.
The [offline suite](tests/test_optimizer.py) covers 38 mutations, missing
fields, certificate limits and coordinated edits to both sides of a proof.

[The CLI](Resume.lean) reads strict `adamw-f32-v1` JSON from a file or `-`.
`saved` holds full row-major cells and intended target routes. Each `loaded`
entry provides a live FQN, optimizer `origin` and nonempty shards in global
offset order, at most one per rank. U+FFFD is reserved to avoid ambiguous
surrogate escapes. Cells hold unsigned binary32 words for weight, exp_avg
and exp_avg_sq. Group indices start at zero with no gaps. The five options
are finite nonnegative binary64 words, with both betas below one. Steps
are natural numbers below 2²⁴. Exit codes are 0 for success, 1 for a state
or certificate mismatch, and 2 for input, usage, budget or tool errors.
Certificates support 64 KiB of JSON, 8 parameters, 64 total cells, 8 axes
and 64 characters per name.

## Can a valid AdamW restore still drift?

All [six captures](examples/continuation) pass the named AdamW check.
In the [missing StepLR case](examples/continuation/scheduler.json), the
weights and both moments match bit for bit after the first update. The
original scheduler halves both rates one step earlier. All 17 weights
differ at step 2.

| PyTorch 2.10 CPU recording | First weight difference from uninterrupted training |
|---|---|
| [Full restore](examples/continuation/replay.json) | None over three batches of 3, 3 and 2 samples |
| [Second seed and dataset size](examples/continuation/reseeded.json) | None over two batches of 4 |
| [Extra random draw](examples/continuation/rng-drift.json) | Step 1 |
| [Reset sampler cursor](examples/continuation/cursor.json) or [swap two IDs](examples/continuation/order.json) | Step 1 |
| [Omit StepLR restore](examples/continuation/scheduler.json) | Step 2. The first update uses the same rate. |

```sh
lake build
out=$(mktemp -d)
trace=examples/continuation/replay.json
python3 -S scripts/continuation.py "$trace" --write "$out/Replay.lean"
python3 -S scripts/continuation.py "$trace" --verify "$out/Replay.lean"
fault=examples/continuation/rng-drift.json
python3 -S scripts/continuation.py "$fault" --write "$out/Drift.lean"  # expected exit 1
python3 -S scripts/continuation.py "$fault" --verify "$out/Drift.lean"  # expected exit 1
```

For these captures, `--verify` rechecks the regenerated proof and returns
the same exit code as `--write`. Exit 1 for `Drift.lean` confirms a rejected
restore. A malformed input, tool failure or certificate mismatch gives 2.
An invalid named optimizer gives 1 before a certificate can be written.

For accepted records, [Lean](Reshard/Continuation.lean) proves equality
of batches, masks, losses, gradients and named AdamW states at every
prefix of the remaining epoch.
The proof uses the checkpoint inputs alone. It preserves shard offsets
across successive local updates. A separate theorem recovers each batch,
generator transition and StepLR rate from the uninterrupted run's draw
table. The [typed tests](tests/Continuation.lean.in) remove the resumed
measurements and check that both proofs still work. Each of the four
fault certificates also proves a difference in first-step batch IDs,
mask or next learning rates.

The [scalar checks](Reshard/UpdateConsistency.lean) compare repeated
inputs across parameters, steps and branches. In the main capture, editing
the same first moment in both histories can leave their bytes equal.
A rejection certificate proves that no shared arithmetic can produce the
conflicting updates. Agreement on repeated inputs is necessary for
deterministic AdamW. It cannot validate every floating-point result.

**L5 for the bounded CPU record.** The two logical ranks share a process.
The model assumes faithful exports, the same data, buffers and training
mode, and common deterministic generator, loss, gradient and scalar
operations. The CPU RNG algorithm and floating-point kernels remain
external. [Recapture, wire format and limits](docs/continuation.md)
explain the distinction between the proofs and bitwise observations.

## Replay a real topology change

[Install Elan](https://github.com/leanprover/elan) with the pinned Lean 4.35.0
toolchain. The Lake project has no third-party dependencies. All commands in
this section run offline with that toolchain.

```sh
lake build
bin=.lake/build/bin/reshard
"$bin" plan examples/layout.json | "$bin" check -
"$bin" check examples/dcp.json
"$bin" locate examples/dcp.json 4 4
"$bin" replay examples/dcp.json examples/values.json
"$bin" emit-lean examples/dcp.json | lake env lean --stdin
```

The [capture script](scripts/capture.py) saved a synthetic 5 × 7 integer
DTensor on **two** CPU/Gloo processes sharded by row, then loaded it on
**three** processes sharded by column. The default DCP planner produced six
tensor reads. The script records its final per-process read items, the
checkpoint metadata, and all 35 input and output [values](examples/values.json).

| Saved rows | Load rank 0, columns 0–2 | Load rank 1, columns 3–5 | Load rank 2, column 6 |
|---|---:|---:|---:|
| 0–2 | 3 × 3 | 3 × 3 | 3 × 1 |
| 3–4 | 2 × 3 | 2 × 3 | 2 × 1 |

For global point `[4,4]`, `locate` reports saved chunk 1 at local `[1,4]`
and load rank 1, local chunk 0 at `[4,1]`. Both identify value **344**.
`replay` runs the Lean execution model on each rank's own reads and checks
every destination value. `emit-lean` outputs a small source file with the
decoded literals, a kernel decision and the reconstruction theorem.
Inspect the literals to check that they represent the intended capture.

## Why destination coverage is insufficient

**Every cell is written exactly once. Could the restored weights still be wrong?**
Yes. Copying the first half of `[0, 1, 2, 3]` twice gives `[0, 1, 0, 1]`.
Both reads fit in their buffers. The [counterexample](examples/shifted.json)
passes a destination coverage test and fails the source coordinate check.
[Lean checks the wrong value at cell 3](tests/Examples.lean).

## Break a plan

Each command below intentionally exits with status 1.

```sh
"$bin" plan examples/gap.json       # saved cell 2 has no owner
"$bin" plan examples/overlap.json   # target cell 2 has two owners
"$bin" check examples/missing.json  # rank 1 lacks a read
"$bin" check examples/shifted.json  # rank 1 reads from local offset 0 instead of 2
```

Swapping two entire rank plans can leave the combined list of reads unchanged
up to order. The [distributed checker](Reshard/Distributed.lean) compares
each rank separately. The [Lean examples](tests/Examples.lean) demonstrate
why combining the lists too early misses this error.


## Full-plan JSON format and assumptions

* A [layout](examples/layout.json) has exactly `version: 1`, a nonempty tensor
  `fqn`, the global `size`, ordered `saved` chunks, and `ranks` in process order.
  Each rank supplies `chunks`. A [trace](examples/dcp.json) adds `items` to
  each rank. A rank may have no chunks. A scalar has shape `[]`.
* Each chunk has global `offsets` and positive `sizes` in elements. The
  half-open interval on each axis is `[offset, offset + size)`.
  The `storage_index` and `dest_index` objects contain `fqn`, global `offset`,
  and the zero-based `index` in the saved or rank-local chunk list.
  A `TENSOR` item's `storage_offsets` and `dest_offsets` are local to those
  chunks. `lengths` gives the copy extent.
* DCP treats an [index as a lookup hint](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/metadata.py).
  This profile requires the exact hints emitted by the
  [PyTorch 2.10 planner helper](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/planner_helpers.py).
  It accepts permutations within a rank and requires one canonical
  [intersection](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/resharding.py)
  per overlapping pair. Alternative read splits, partial loads, replicas,
  empty extents and byte objects are outside this profile.
* Replay uses `saved_values` in stored chunk order and `target_values` in
  rank order then local chunk order. Each inner array is a dense row-major
  sequence of signed integers. The theorem works for arbitrary payloads
  under stable source contents, distinct logical buffers and exact copies.
* The proof starts at the typed data structures. The JSON adapter, capture
  script, DCP implementation, storage integrity, address arithmetic in a
  machine word, concurrent writes and device transfers are outside the proof.
  Version 1 reads JSON only. The separate version 2 restore command reads
  dense safetensors files directly. Neither mode loads Python pickles.

`-` reads a document from standard input. `batch plan` and `batch check`
read one document per line and return the largest status. Exit codes are 0
for success, 1 for a rejected layout, plan or replay, and 2 for input,
usage or budget errors. The [decoder](Reshard/Json.lean) rejects duplicate
or unexpected fields, non-integer numeric syntax, and mismatched ranks.
CLI limits include 8 MiB per document, 64 axes, 512 chunks per side,
512 processes, 4,096 candidate pairs and 4,096 reads. There are separate
work limits for endpoint scans, [value replay](Reshard/Replay.lean)
(up to 65,536 elements), and [kernel certificates](Reshard/Certificate.lean).
The general theorems have no such size limits.

## Reproduce

```sh
scripts/check.sh                    # Lean and Python 3.10+, no network
python3.13 -m venv .venv            # optional Linux CPU/Gloo checks
.venv/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
PYTHON=.venv/bin/python scripts/check.sh --torch
.venv/bin/python -m pip install --only-binary=:all: -r requirements-hf.txt
PYTHON=.venv/bin/python scripts/check.sh --hf  # includes --torch and live Hub restores
```

The default suite runs `leanchecker`, an [axiom audit](tests/Audit.lean),
the kernel certificate and a tampered copy, and [97 plan mutations](tests/test_cli.py).
The [independent cell oracle](tests/test_oracle.py) verifies 14,630 layouts,
including each rejection witness. It covers every ordered pair of the
34 tilings of a 2 × 3 grid and 360 additional layouts with tensor ranks
0 through 5. The optional suite repeats the [distributed capture](examples/capture.json)
locally and compares [all 7,687 read items across 1,516 plans](tests/torch_diff.py)
with PyTorch 2.10.0 field by field.

[Apache-2.0](LICENSE)
