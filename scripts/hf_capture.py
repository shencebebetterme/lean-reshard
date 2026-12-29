#!/usr/bin/env python3
"""Observe local PyTorch DCP loading of a sharded Hugging Face safetensors directory."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import timedelta
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import torch
import torch.distributed as dist
from torch.distributed import checkpoint as dcp
from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

INDEX = "model.safetensors.index.json"
PROFILE = {"embed.weight": "shard:1", "head.weight": "shard:0", "norm.weight": "replicate"}
DTYPES = {
    torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16",
    torch.float64: "F64", torch.int64: "I64", torch.int32: "I32",
    torch.int16: "I16", torch.int8: "I8", torch.uint8: "U8",
}


def check_versions():
    if sys.byteorder != "little":
        raise RuntimeError("capture requires a little-endian host")
    expected = {"huggingface_hub": "1.6.0", "safetensors": "0.7.0", "torch": "2.10.0"}
    for package, pin in expected.items():
        if version(package).split("+")[0] != pin:
            raise RuntimeError(f"expected {package}=={pin}")
    if torch.version.git_version != "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0":
        raise RuntimeError("PyTorch source revision differs from the captured release")


def bit_patterns(tensor: torch.Tensor) -> list[int]:
    """Unsigned little-endian words. No conversion through Python floating point."""
    width = tensor.element_size()
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return [int.from_bytes(raw[i:i + width], "little") for i in range(0, len(raw), width)]


class Observe(dcp.DefaultLoadPlanner):
    def finish_plan(self, plan):
        self.final = super().finish_plan(plan)
        return self.final


def worker(rank: int, world: int, root: Path, specs: dict, scratch: Path):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", rank=rank, world_size=world, init_method=(scratch / "store").as_uri(),
        timeout=timedelta(seconds=90),
    )
    try:
        mesh = init_device_mesh("cpu", (world,))
        state = {}
        for name, (shape, dtype, axis) in specs.items():
            placement = Replicate() if axis is None else Shard(axis)
            blank = torch.zeros(shape, dtype=dtype)
            # Every process already has the same empty buffer. Avoid a redundant Gloo
            # broadcast of initialization data, including unsupported scalar types.
            state[name] = distribute_tensor(blank, mesh, [placement], src_data_rank=None)
        observer = Observe()
        reader = HuggingFaceStorageReader(str(root))
        dcp.load(state, storage_reader=reader, planner=observer)
        result = {}
        for name, value in state.items():
            matches = [r for r in observer.final.items if r.dest_index.fqn == name]
            if len(matches) != 1:
                raise ValueError(f"expected one read per whole-source tensor, got {len(matches)}")
            item = matches[0]
            file = Path(reader.storage_data[item.storage_index].relative_path)
            local = value.to_local()
            chunks = value.__create_chunk_list__()
            if len(chunks) != 1 or chunks[0].sizes != local.shape:
                raise ValueError("expected one materialized local DTensor chunk")
            result[name] = {
                "file": file.name, "dtype": DTYPES[local.dtype],
                "chunks": [asdict(chunks[0])],
                "items": [dict(asdict(item), type=item.type.name)],
                "bits": bit_patterns(local),
            }
        if len(observer.final.items) != len(result):
            raise ValueError("unmatched read items")
        (scratch / f"{rank}.json").write_text(json.dumps(result), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def capture(directory: Path, placements: dict[str, str], *, world: int = 2) -> dict:
    """Read selected keys with a one-dimensional CPU mesh. Call inside a __main__ guard."""
    check_versions()
    directory = Path(directory).resolve(strict=True)
    if not 1 <= world <= 32 or not placements:
        raise ValueError("nonempty placements and a world size from 1 to 32 required")
    if not (directory / INDEX).is_file():
        raise FileNotFoundError(f"expected {INDEX} in the checkpoint directory")
    files = list(directory.glob("*.safetensors"))
    if not files or any(f.is_symlink() or not f.is_file() for f in files):
        raise ValueError("expected regular local safetensors files")
    if sum(f.stat().st_size for f in files) > 16 * 1024 * 1024:
        raise ValueError("checkpoint exceeds the 16 MiB demonstration budget")
    # Read actual metadata as the DCP reader does. The Lean CLI separately checks the HF index.
    md = HuggingFaceStorageReader(str(directory)).read_metadata().state_dict_metadata
    specs = {}
    for name, requested in sorted(placements.items()):
        descriptor = md[name]
        if descriptor.properties.dtype not in DTYPES or len(descriptor.chunks) != 1:
            raise ValueError(f"expected a supported, whole source for {name}")
        shape = list(descriptor.size)
        if not all(shape) or len(shape) > 64:
            raise ValueError(f"unsupported shape {shape}")
        axis = None
        if requested != "replicate":
            if not re.fullmatch(r"shard:(0|[1-9][0-9]*)", requested):
                raise ValueError("expected replicate or shard:AXIS")
            axis = int(requested[6:])
            if axis >= len(shape):
                raise ValueError(f"invalid dimension {axis} for {name}")
            width = (shape[axis] + world - 1) // world
            if width * (world - 1) >= shape[axis]:
                raise ValueError("choose a shard dimension with no empty local chunks")
        specs[name] = (shape, descriptor.properties.dtype, axis)
    with tempfile.TemporaryDirectory(prefix="hf-reshard-") as tmp:
        scratch = Path(tmp)
        torch.multiprocessing.spawn(worker, args=(world, directory, specs, scratch), nprocs=world)
        ranks = [json.loads((scratch / f"{i}.json").read_text()) for i in range(world)]
    return {"version": 2, "world_size": world, "placements": placements, "ranks": ranks}


class Tiny(torch.nn.Module):
    """Five independent tensors. All values are deterministic and stored as persistent buffers."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Module()
        self.head = torch.nn.Module()
        self.norm = torch.nn.Module()
        self.extra = torch.nn.Module()
        matrix = torch.arange(35, dtype=torch.float32).reshape(5, 7)
        # Export a non-contiguous view. Hub materializes its logical values in row-major order.
        self.embed.register_buffer("weight", (matrix / 7 - 3).bfloat16().t())
        self.head.register_buffer("weight", (matrix / 11 + 1).half())
        self.head.register_buffer("bias", torch.arange(5, dtype=torch.float32) / 3)
        self.norm.register_buffer("weight", torch.tensor([-0.0, 1.25, -1.75, 0.5, 0.0]))
        self.extra.register_buffer("step", torch.tensor([41, 42, 43], dtype=torch.int64))


def demo(directory: Path) -> dict:
    """Create a new tiny sharded export and compare Hub's loader with PyTorch DCP."""
    from huggingface_hub import load_torch_model, save_torch_state_dict

    check_versions()
    directory.mkdir()
    model = Tiny()
    original = model.state_dict()
    save_torch_state_dict(original, directory, max_shard_size=96, safe_serialization=True)
    reference = Tiny()
    for tensor in reference.buffers():
        tensor.zero_()
    load_torch_model(reference, directory, strict=False, safe=True)
    for name, value in reference.state_dict().items():
        if bit_patterns(value) != bit_patterns(original[name]):
            raise ValueError(f"Hub reload changed {name}")
    result = capture(directory, PROFILE, world=3)
    for rank in result["ranks"]:
        for name, local in rank.items():
            chunk = local["chunks"][0]
            region = tuple(slice(a, a + b) for a, b in zip(chunk["offsets"], chunk["sizes"], strict=True))
            if bit_patterns(reference.state_dict()[name][region]) != local["bits"]:
                raise ValueError(f"DCP differs from the Hub reconstruction of {name}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    use = sub.add_parser("capture", help="capture an existing local HF shard directory")
    use.add_argument("directory", type=Path)
    use.add_argument("output", type=Path)
    use.add_argument("--world", type=int, default=2)
    use.add_argument("--placements", type=json.loads, required=True)
    create = sub.add_parser("demo", help="write a fresh demo into a new directory")
    create.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "demo":
        trace = demo(args.directory)
        output = args.directory / "restore.json"
    else:
        trace = capture(args.directory, args.placements, world=args.world)
        output = args.output
    with output.open("x", encoding="utf-8") as out:
        json.dump(trace, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print(f"Captured {trace['world_size']} ranks and {len(trace['placements'])} requested tensors")


if __name__ == "__main__":
    main()
