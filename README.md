# Lean Checkpoint Resharding

[中文](README.zh-CN.md) · [Lean Portfolio](https://github.com/shencebebetterme/lean-portfolio) · [HF shard restore](docs/hugging-face.md) · [Proof entry point](Reshard/Distributed.lean) · [Captured plan](examples/dcp.json)

**Every cell is written exactly once. Could the restored weights still be wrong?**
Yes. Copying the first half of `[0, 1, 2, 3]` twice gives `[0, 1, 0, 1]`.
Both reads fit in their buffers. The [counterexample](examples/shifted.json)
passes a destination coverage test and fails the source coordinate check.
[Lean checks the wrong value at cell 3](tests/Examples.lean).

This project plans and checks rectangular tensor copies in the style of
[PyTorch Distributed Checkpoint (DCP)](https://docs.pytorch.org/docs/2.10/distributed.checkpoint.html).
For tensors of any rank, a successful full-plan check gives one writer per
global cell and the correct value at every rank-local destination.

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
"$bin" check examples/optimizer/adam.json
"$bin" check examples/optimizer/positional.json  # expected exit 1
"$bin" emit-lean examples/optimizer/adam.json | lake env lean --stdin
scripts/check_optimizer.sh
PYTHON=.venv/bin/python scripts/check_optimizer.sh --torch  # requirements-torch.txt
```

The [capture](scripts/optimizer_capture.py) trains four CPU parameters in two
groups with autograd, including one late-starting parameter. It exports DCP
`get_optimizer_state_dict` before and after loading, then runs a fourth step.
Across [all six orders of three equal-shaped tensors](examples/optimizer/differential.json),
DCP `set_optimizer_state_dict` preserves all weights, moments and steps bit
for bit. With `Optimizer.load_state_dict`, only the original order does so.
All five divergent cases are rejected. The offline suite includes 26 mutations,
an axiom audit and a kernel test that changes a single saved moment.

**Scope (L5 for the exported record).** [The Lean model](Reshard/Optimizer.lean)
proves that accepted records recover every named parameter (`by_name`) and
rank-local cell (`local_cell`). Under identical input, RNG, buffers, training
mode and deterministic gradient and arithmetic functions, `next_step` and
`next_local` give the same bias-corrected AdamW update, including decoupled
decay, both moments and the corresponding global gradient slice. The dense
model increments each parameter's step once. It assumes all gradients present.
The theorem starts at typed records and assumes faithful complete exports,
stable FQNs, source attribution and intended layout. The two logical rank
slices use `tensor_split` on a single process. Distributed optimizer I/O,
aliasing, mixed precision, AMSGrad, scheduler state, PyTorch kernel rounding
and RNG restoration are outside this claim.

[The CLI](Resume.lean) reads strict `adamw-f32-v1` JSON from a file or `-`.
`saved` holds full row-major cells and the intended target map. Each `loaded`
entry identifies the live name, optimizer source `origin`, and nonempty shards
in global offset order, at most one per rank. Each cell is a triple of
unsigned binary32 words for weight, exp_avg and exp_avg_sq. The five group
options use binary64 words. Steps are natural numbers below 2²⁴. The checker
compares group indices, options, shape, provenance, target rank/offset/count
and payload. Exit codes are 0 for success, 1 for mismatch, 2 for input,
usage or budget errors. Kernel certificates support up to 8 parameters,
64 total cells, 8 axes and 64 characters per name.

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

## What the kernel establishes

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
