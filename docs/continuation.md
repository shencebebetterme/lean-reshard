# Stochastic continuation after an AdamW restore

[中文](continuation.zh-CN.md) · [Project](../README.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

The [main capture](../examples/continuation/replay.json) checkpoints after
IDs `[3,6,1]`. The next three batches should be `[5,4,0]`, `[2,10,9]` and
`[8,7]`. In the [missing scheduler case](../examples/continuation/scheduler.json),
the first AdamW update and both moments are bitwise identical. The original
scheduler then halves its two rates. The fresh scheduler waits one more
update. All 17 weights diverge at step two.

## Replay and recapture

Lean 4.35.0 and Python 3.10+ suffice for the offline commands.

```sh
lake build
out=$(mktemp -d)
trace=examples/continuation/replay.json
python3 -S scripts/continuation.py "$trace" --write "$out/Replay.lean"
python3 -S scripts/continuation.py "$trace" --verify "$out/Replay.lean"
python3 -W error tests/test_continuation.py
```

For a new CPU capture, use the [pinned packages](../requirements-torch.txt)
on Linux. The data and model are generated locally. No external checkpoints
or pickle files are read.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
out=$(mktemp -d)
.venv/bin/python scripts/continuation_capture.py --out "$out/cases"
diff -r examples/continuation "$out/cases"
python3 -S scripts/continuation.py "$out/cases/reseeded.json" --write "$out/Second.lean"
.venv/bin/python tests/continuation_integration.py
```

Omitting `--out` checks the six committed recordings byte for byte.
The [capture](../scripts/continuation_capture.py) freezes one PyTorch
`RandomSampler` permutation, calls CPU dropout at probability 1/2 on
strictly positive five-feature rows, differentiates the actual masked
inputs and steps AdamW, then StepLR. It copies model weights, named DCP
optimizer state, sampler, scheduler and all 5,056 bytes of the CPU generator
before continuing either branch. Restoration changes the parameter order.
The script verifies slot ownership by object identity and checks the
separate rank-local AdamW updates against the dense restored optimizer
after each step. Two logical ranks run inside one CPU process.

The six committed runs have 18 restored steps and 36 rank-local updates.
The [additional live test](../tests/continuation_integration.py) varies
batch sizes, checkpoint offsets, seeds and scheduler periods across 12
more checkpoints with 39 restored steps. It replays all 113 dropout draws
from the incoming generator bytes, including the six committed cases,
and compares the masks and outgoing bytes. It checks each rate transition
against binary64 multiplication.

## Read the certificate

The [library](../Reshard/Continuation.lean) separates five claims.

1. `continuation` uses only `checkpointOK`. The named optimizer check
   establishes initial lookup equality and packed shard offsets. The
   sampler, generator and StepLR records agree. At each step the gradient
   can depend on every parameter, the batch indices and the dropout mask.
   `step_assemble` proves that independent updates at the reported offsets
   yield the dense result. `preserve` permits induction over any requested
   step count, stopping at epoch end. The conclusion includes the loss,
   gradient, weights, moments, clocks, scheduler and next generator.
2. `replay_events` derives every resumed batch, mask, generator transition,
   cursor and learning rate from the uninterrupted branch alone. A finite
   table uses the incoming generator and element count as a key. Conflicting
   draws for one key fail. [Typed controls](../tests/Continuation.lean.in)
   erase both histories for the first proof, then erase just the resumed
   history for this one. They also prove that resetting only the cursor can
   invalidate the conclusion while all named optimizer checks still pass.
3. `recorded` compares the two observed histories bit for bit. `coverage`
   derives the entire remaining sampler suffix, with no repeated IDs. The
   [offline suite](../tests/test_continuation.py) checks 32 mutations of the
   state and observations and eight conflicting scalar updates in Lean.
4. [`Update.necessary`](../Reshard/UpdateConsistency.lean) proves that any
   fixed implementation of the modeled scalar operations must return the
   same result on repeated inputs. `consistent_updates` checks both branches
   together. `update_coverage` accounts for every scalar in every frame.
5. `distinguish` handles all four captured faults. Both histories must
   replay against a single deterministic table built from the union of
   observed draws. A first-step difference in IDs, masks or the next
   rates then separates the modeled executions for any shared arithmetic.
   The missing scheduler already changes the next rate at step one. Its
   effect on the observed weights arrives one step later.

The [CLI](../scripts/continuation.py) reports JSON. Exit 0 accepts, 1
diagnoses a domain fault, and 2 signals malformed input, budget, tool or
certificate errors. Each valid named optimizer record can produce a fresh
`--write` file, including a rejection proof for any of the four captured
faults. For these faults `--verify` confirms the proof and returns 1.
An invalid named optimizer is diagnosed before certificate emission.
The verifier regenerates from the JSON, checks exact certificate bytes and
runs Lean with `--trust=0` on the regenerated source. Appending a newline
to the JSON changes its SHA-256 binding. No supplied proof is executed.
**A certificate reveals the weights, optimizer and generator state.**

## When both branches contain the same error

The first frame of [replay.json](../examples/continuation/replay.json)
has zero gradients for both `left[0]` and `skip[0]` (flat indices 0 and 10).
Their incoming moments and betas agree even though the weights differ.
Flip one bit of the new first moment at index 0 in **both** histories.
The two arrays remain identical. The checker now returns 1 and names the
two conflicting indices. Run the regression with this command.

```sh
python3 -S tests/test_continuation.py TestContinuation.test_deterministic_updates
```

For this edit, `ContinuationReplay.aligned` proves the checkpoint, sampler,
generator and scheduler checks still pass and the two histories agree.
`ContinuationReplay.impossible` proves no shared scalar arithmetic can
produce those AdamW updates. The checker compares raw words in three
separate tables across parameters, batches and branches.

| Result | Inputs that must agree for comparison |
|---|---|
| First moment | Previous first moment, gradient, β₁ |
| Second moment | Previous second moment, gradient, β₂ |
| Weight | Previous weight and both moments, gradient, previous parameter step, applied rate, both betas, epsilon and decay |

The first incoming cell comes from the named checkpoint, then each frame
supplies the incoming cells for its successor. A changed learning rate
separates weight inputs in the missing scheduler case. Moment comparisons
remain valid across that rate change. The two branches share one table per
result but each starts from the checkpoint.

## Wire format and limits

The top-level object has exactly these fields. Numbers are unsigned
integers. The decoder rejects duplicate keys and unsolicited fields.

| Field | Meaning |
|---|---|
| `profile` | `cpu-dropout-steplr-v1` |
| `optimizer` | Existing [named AdamW record](../README.md#does-training-resume-with-the-right-optimizer-state) with saved parameters and loaded shards |
| `rng_base` | Saved CPU generator, 5,056 bytes in lowercase hex |
| `saved`, `restored` | Frozen `order` of IDs 0 through N−1, consumed sample `cursor`, `batch` width, `rng` and `schedule` |
| `reference`, `resumed` | Observations from the uninterrupted and restored CPU branches through epoch end |

`schedule` contains the StepLR `period`, binary64 `gamma` word for 1/2,
`epoch` (PyTorch `last_epoch`), `calls` (`_step_count`), `initial` group
rates and current `rates`. Rates are positive normal binary64 words and
must stay normal. A halving subtracts 2⁵² from the encoding. The sampler
cursor must start on a batch boundary with at least one sample remaining.

Each observation has `ids`, a flat binary `mask`, binary32 word `loss`,
`gradients`, post-step `cells` (weight, first moment, second moment) and
`steps`. Parameter-indexed arrays follow saved FQN order. `rates` are
applied before the scheduler update. `next_rates`, `epoch`, `calls` and
`cursor` describe the next state. `rng_in` and `rng` are incoming and
outgoing generator patches. All patches, including the checkpoint fields,
are relative to `rng_base` and contain strictly increasing
`[byte_offset,new_byte]` pairs with no unchanged bytes. The saved patch
is empty. The decoder expands each state to 79 little-endian 64-byte
blocks before emitting Lean.

The CLI supports 128 KiB of JSON, 64 sample IDs, batch width at most 64,
eight steps per branch and the AdamW certificate limits of eight parameters,
64 cells, eight axes and 64 characters per name. A generated certificate
is capped at 512 KiB.

## Trust boundary

The model assumes a complete, truthful export with stable names and
identical data, training mode, dropout scaling, model buffers, dense
gradient function, generator transition and scalar operations. It does
not verify the CPU RNG algorithm or IEEE kernels. The repeated-input check
is necessary for deterministic AdamW. Passing it does not establish that
any arithmetic reproduces the observations. Lean does not recompute losses,
gradients or arbitrary floating-point updates. Editing both copies of a
loss or a final weight with no other matching input can still pass. Keep
the original trusted bytes and regenerate proofs after verifier upgrades.
Capture, JSON decoding and the digest comparison are outside Lean.
The scope is a single frozen permutation. New epochs, worker-local
or CUDA RNGs, prefetched batches, mixed precision and distributed optimizer
I/O are outside this profile.
