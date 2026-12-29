# From Hugging Face shards to PyTorch DTensor buffers

[中文说明](hugging-face.zh-CN.md) · [Project](../README.md) · [Trace](../examples/hf/restore.json) · [Index](../examples/hf/model.safetensors.index.json)

The Hub index assigns each named tensor to a file. The PyTorch 2.10
[HuggingFaceStorageReader](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/checkpoint/hf_storage.py)
discovers tensor names from the shard headers. In our example, swapping
`embed.weight` and `head.weight` in the index leaves the DCP result unchanged.
The same files can therefore disagree with their published routing table.
[The live test](../tests/hf_integration.py) reproduces this by changing only
the index before a second distributed load.

## Try it offline

With Lean 4.35.0 installed, the committed binary fixtures need no Python or network.

```sh
lake build reshard
bin=.lake/build/bin/reshard
trace=examples/hf/restore.json
index=examples/hf/model.safetensors.index.json
"$bin" restore "$trace" "$index"
"$bin" restore "$trace" examples/hf/swapped.index.json  # exit 1, index_mismatch
"$bin" emit-restore "$trace" "$index" embed.weight | lake env lean --stdin
```

The [Hub exporter](https://github.com/huggingface/huggingface_hub/blob/v1.6.0/src/huggingface_hub/serialization/_torch.py)
saved a small CPU module with a 96-byte shard budget. It materialized a
non-contiguous transposed embedding as a dense row-major tensor. The Hub's
`load_torch_model` restored all five tensors to a separate module. PyTorch
DCP then restored three named tensors onto a one-dimensional CPU mesh. Each
process supplied the same keys, as required by
[`dcp.load`](https://docs.pytorch.org/docs/2.10/distributed.checkpoint.html).
The capture uses zero-filled destinations and the same dtype as the file.

| Tensor | File / byte interval | Placement | Local shapes on ranks 0, 1, 2 |
|---|---|---|---|
| `embed.weight` BF16 | 1 / [112, 182) | Shard(1) | 7 × 2, 7 × 2, 7 × 1 |
| `head.weight` F16 | 2 / [196, 266) | Shard(0) | 2 × 7, 2 × 7, 1 × 7 |
| `norm.weight` F32 | 3 / [192, 212) | Replicate | 5, 5, 5 |
| `head.bias` F32 | 2 / [176, 196) | omitted | no reads |
| `extra.step` I64 | 3 / [168, 192) | omitted | no reads |

All offsets start at the beginning of the corresponding file. The three
files contain 204 payload bytes. Of these, 160 belong to requested tensors.
Including replicas the checker compares 200 bytes, or 85 raw element words.
It checks every descriptor, including the two omitted tensors. It makes no
claim about the values of those two payloads.

Try changing the sign of the first zero in a single replica. A numerical
comparison would consider the two zeros equal. The report identifies rank
2, `norm.weight[0]`, file byte offset 192 and words 2147483648 and 0.

```sh
python3 -c 'import json,sys
t = json.load(sys.stdin)
t["ranks"][2]["norm.weight"]["bits"][0] = 0
print(json.dumps(t))' < "$trace" | "$bin" restore - "$index"
```

## Capture a local checkpoint

The optional integration uses Linux, a little-endian CPU, Gloo on loopback,
[PyTorch 2.10.0+cpu](../requirements-torch.txt), NumPy 2.3.5,
[Hugging Face Hub 1.6.0 and safetensors 0.7.0](../requirements-hf.txt).
After the packages are installed, all test inputs are local.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
.venv/bin/python -m pip install --only-binary=:all: -r requirements-hf.txt
PYTHON=.venv/bin/python scripts/check.sh --hf

tmp=$(mktemp -d)
.venv/bin/python scripts/hf_capture.py demo "$tmp/export"
.venv/bin/python scripts/hf_capture.py capture "$tmp/export" "$tmp/trace.json" \
  --world 2 --placements '{"embed.weight":"shard:0","norm.weight":"replicate"}'
.lake/build/bin/reshard restore "$tmp/trace.json" "$tmp/export/model.safetensors.index.json"
```

`demo` requires a new directory. For your own data, pass an existing sharded
Hub directory to `capture`, a fresh output filename and a JSON placement map.
Use `save_torch_state_dict` with `safe_serialization=True` and a sufficiently
small `max_shard_size` to produce a real index. Keep the input directory
stable during capture and checking. The [Python API](../scripts/hf_capture.py)
is `capture(Path(directory), placements, world=2)`. Call it under an
`if __name__ == "__main__"` guard so Python can spawn fresh processes.

The [placement rule](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/torch/distributed/tensor/placement_types.py)
uses chunk width `ceil(size[axis] / world)`. A shorter final chunk is valid.
Choose an axis for which every process gets a nonempty chunk. This is an
explicit subset of keys to restore. Missing requested keys fail. The
capture uses the standard load planner, with an observer recording the
final `ReadItem` list and corresponding reader file routes.

## Contract and proof boundary

* The [version 2 trace](../examples/hf/restore.json) declares `world_size`
  and `placements`. The `ranks` array is in process order. Each process
  must report the exact requested names. Each record has a basename
  `file`, `dtype`, one DTensor chunk in `chunks`, its DCP `items` and
  unsigned row-major bit patterns in `bits`. The request map is an input.
  Inspect it separately to ensure it covers every weight you intended.
* The [adapter](../Reshard/Shards.lean) reads regular local files named
  `model-XXXXX-of-XXXXX.safetensors` alongside the supplied index. It accepts
  `metadata.total_size` and `weight_map` in the index. A dense
  [safetensors](https://github.com/huggingface/safetensors/blob/v0.7.0/README.md#format)
  header can omit `__metadata__` or specify only `{"format":"pt"}`.
  Every tensor occupies one file. The supported types are BF16, F16, F32,
  F64, I8, I16, I32, I64 and U8, with positive extents and up to 64 axes.
* [`packed_cover` and `verified_file`](../Reshard/Routing.lean) establish
  payload coverage and unique routing. [`verify_shards`, `verify_replicas`
  and `verify_byte`](../Reshard/Dense.lean) establish partition coverage,
  equal replica bits and the actual bounded source byte for each observed
  word. [`emit-restore`](../Reshard/RestoreCertificate.lean) specializes
  these checks to a selected tensor. It embeds the **entire selected file**
  and the decoded names and routing table. Keep certificates private if any
  embedded tensor is private.
* The theorem starts at typed descriptors, the byte array and the observation
  record. File discovery, JSON parsing, capture fidelity, concurrency and
  dtype conversions fall outside the proof. An accepted replay checks
  consistency with the supplied bytes. It provides no source authentication.
  The [independent tests](../tests/test_restore.py) include exact binary
  replay, modified traces, invalid headers, swapped routes, a kernel
  certificate mutation and a separate one-bit change in every selected byte.
* Limits are 16 MiB of shard files, 128 files, 512 keys, 32 processes, 1 MiB
  per header, 8 MiB per JSON document, 65,536 local words per tensor and rank,
  262,144 observed words total. For certificates, use up to 4 axes, 8 ranks,
  16 indexed tensors, 128-character names, 4,096 bytes in the selected file
  and 128 words in the selected observations. These limits are for the CLI.
  Exit status 1 indicates a failed comparison and 2 indicates a malformed,
  unsupported or over-budget input.

## Partial and overlapping local requests

`reshard requests examples/requests.json` accepts the original version 1
trace format. This sample splits six source cells across two chunks. Two
processes ask for the same middle four cells, one asks for an additional
two overlapping cells under a different local key and one asks for nothing.
[The general proof](../Reshard/Requests.lean) counts writers per destination
key within each process, proves equality where replicas overlap and preserves
unrequested buffers. The strict `check` mode continues to require a full
partition of the global destination.
