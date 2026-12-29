#!/usr/bin/env python3
"""Save a CPU DTensor on two local ranks, reload on three and check the committed trace."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
import warnings

import torch
import torch.distributed as dist
from torch.distributed import checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

ROOT = Path(__file__).resolve().parents[1]
FQN = "decoder.layers.0.mlp.weight"
VERSION = "2.10.0"
COMMIT = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
SAVE_WORLD, LOAD_WORLD = 2, 3


class Capture(dcp.DefaultLoadPlanner):
    """Observe the final per-rank ReadItems without changing PyTorch's plan."""

    def finish_plan(self, plan):
        final = super().finish_plan(plan)
        self.items = final.items
        return final


def worker(rank: int, world: int, phase: str, folder: Path) -> None:
    warnings.filterwarnings("ignore", message="TypedStorage is deprecated.*", category=UserWarning)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world, timeout=timedelta(seconds=90),
        init_method=(folder / f"{phase}.store").as_uri(),
    )
    try:
        mesh = init_device_mesh("cpu", (world,))
        original = (torch.arange(35, dtype=torch.int64) * 17 - 200).reshape(5, 7)
        saving = phase == "save"
        value = distribute_tensor(
            original if saving else torch.full_like(original, -999),
            mesh, [Shard(0 if saving else 1)],
        )
        checkpoint = folder / "checkpoint"
        chunks = value.__create_chunk_list__()
        if len(chunks) != 1:
            raise ValueError("This capture expects one local chunk per rank")
        record = {"chunks": [asdict(c) for c in chunks]}
        if saving:
            dcp.save({FQN: value}, checkpoint_id=checkpoint)
        else:
            planner = Capture()
            dcp.load({FQN: value}, checkpoint_id=checkpoint, planner=planner)
            record["items"] = [dict(asdict(r), type=r.type.name) for r in planner.items]
        local = value.to_local()
        region = tuple(slice(start, start + length)
                       for start, length in zip(chunks[0].offsets, chunks[0].sizes, strict=True))
        torch.testing.assert_close(local, original[region], rtol=0, atol=0)
        record["values"] = local.contiguous().flatten().tolist()
        (folder / f"{phase}{rank}.json").write_text(json.dumps(record), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def run(folder: Path) -> dict[str, dict]:
    # No shared rendezvous service, GPUs, external checkpoint files or remote hosts.
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    for phase, world in [("save", SAVE_WORLD), ("load", LOAD_WORLD)]:
        torch.multiprocessing.spawn(worker, args=(world, phase, folder), nprocs=world)
    reader = dcp.FileSystemReader(folder / "checkpoint")
    md = reader.read_metadata().state_dict_metadata[FQN]
    saved = [asdict(c) for c in md.chunks]
    sources = [json.loads((folder / f"save{r}.json").read_text()) for r in range(SAVE_WORLD)]
    ranks = [json.loads((folder / f"load{r}.json").read_text()) for r in range(LOAD_WORLD)]
    by_offset = {tuple(s["chunks"][0]["offsets"]): s["values"] for s in sources}
    values = {
        "saved_values": [by_offset[tuple(c.offsets)] for c in md.chunks],
        "target_values": [r.pop("values") for r in ranks],
    }
    trace = {"version": 1, "fqn": FQN, "size": list(md.size), "saved": saved, "ranks": ranks}
    layout = {**trace, "ranks": [{"chunks": r["chunks"]} for r in ranks]}
    capture = {
        "torch": VERSION, "git_version": COMMIT, "dtype": str(md.properties.dtype),
        "backend": "gloo", "device": "cpu", "save": {"world": SAVE_WORLD, "shard": 0},
        "load": {"world": LOAD_WORLD, "shard": 1},
    }
    return {"dcp": trace, "layout": layout, "values": values, "capture": capture}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the four tracked fixtures")
    args = parser.parse_args()
    if torch.__version__.split("+")[0] != VERSION or torch.version.git_version != COMMIT:
        raise RuntimeError(f"expected torch {VERSION} ({COMMIT})")
    with tempfile.TemporaryDirectory(prefix="reshard-dcp-") as td:
        fixtures = run(Path(td))
    for name, content in fixtures.items():
        path = ROOT / "examples" / f"{name}.json"
        text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
        if args.write:
            path.write_text(text, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != text:
            raise ValueError(f"capture changed: {path}")
    print("DCP CPU/Gloo 2→3 ranks: 35 exact values, 6 tensor reads, 4 fixtures checked")


if __name__ == "__main__":
    main()
