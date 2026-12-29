"""Re-export real shards, compare independent loaders and exercise a stale HF index."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

import torch
from huggingface_hub import save_torch_state_dict

from cases import call, ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from hf_capture import INDEX, bit_patterns, capture, demo


def replay(directory, trace, code=0):
    return json.loads(call("restore", "-", directory / INDEX, raw=trace, code=code))


def original_export(directory: Path):
    real = demo(directory)
    reference = ROOT / "examples" / "hf"
    assert real == json.loads((reference / "restore.json").read_text())
    for path in directory.iterdir():
        assert path.read_bytes() == (reference / path.name).read_bytes(), path
    result = replay(directory, real)
    assert result["values_checked"] == 85 and result["reads"] == 9
    print("HF export → Hub full reload → DCP partial restore: 3 shards, 5 tensors, 3 ranks")

    # DCP discovers weights by scanning files. Swap two index entries without touching any data.
    index = json.loads((directory / INDEX).read_text())
    names = index["weight_map"]
    names["embed.weight"], names["head.weight"] = names["head.weight"], names["embed.weight"]
    assert index == json.loads((reference / "swapped.index.json").read_text())
    (directory / INDEX).write_text(json.dumps(index), encoding="utf-8")
    actual = capture(directory, real["placements"], world=3)
    assert actual == real
    assert replay(directory, actual, code=1)["reason"] == "index_mismatch"
    print("Stale HF index: DCP returned identical values, Lean rejected the swapped routes")


def all_dtypes(directory: Path):
    directory.mkdir()
    # Keep exact NaN payloads, negative zero and integer extrema. Use two shard dimensions.
    f32 = torch.tensor([0, -2147483648, 0x7FC00001, 0x7FC00002, 0x7F800000, -8388608],
                       dtype=torch.int32).view(torch.float32).reshape(2, 3)
    state = {
        "projection.weight": f32,
        "expansion.weight": torch.arange(20, dtype=torch.float64).reshape(4, 5).t(),
        "half.weight": torch.arange(18, dtype=torch.float16).reshape(3, 6),
        "bfloat.weight": torch.arange(18, dtype=torch.bfloat16).reshape(6, 3),
        "step": torch.tensor([-(2**63), 0, 2**63 - 1], dtype=torch.int64),
        "layers": torch.tensor([-(2**31), 2**31 - 1], dtype=torch.int32),
        "signed": torch.tensor([-32768, 32767], dtype=torch.int16),
        "delta": torch.tensor([-128, 127], dtype=torch.int8),
        "mask": torch.tensor([0, 255], dtype=torch.uint8),
    }
    modes = {name: "replicate" for name in state}
    modes.update({"projection.weight": "shard:1", "expansion.weight": "shard:0",
                  "bfloat.weight": "shard:1", "delta": "shard:0"})
    save_torch_state_dict(state, directory, max_shard_size=96, safe_serialization=True)
    trace = capture(directory, modes, world=2)
    for name, tensor in state.items():
        mode = modes[name]
        if mode == "replicate":
            expected = [tensor, tensor]
        else:
            expected = torch.chunk(tensor, 2, dim=int(mode[6:]))
        for values, record in zip(expected, trace["ranks"], strict=True):
            assert record[name]["bits"] == bit_patterns(values)
    result = replay(directory, trace)
    assert result["reads"] == 18 and result["tensors"] == 9
    assert len({w["dtype"] for w in result["weights"]}) == 9
    print(f"DCP 2 ranks, 9 dtypes, 2 NaN payloads and signed zeros: {result['values_checked']} words")


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    with tempfile.TemporaryDirectory(prefix="reshard-hf-test-") as td:
        original_export(Path(td) / "default")
        all_dtypes(Path(td) / "dtypes")
