"""Small, reproducible cell-enumeration oracle. No interval-intersection formula."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import random
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".lake" / "build" / "bin" / "reshard"


def call(*args, raw=None, code=0):
    text = raw if isinstance(raw, str) or raw is None else json.dumps(raw)
    proc = subprocess.run([BIN, *args], input=text, capture_output=True, text=True, timeout=90)
    assert proc.returncode == code, (args, proc.returncode, proc.stderr[:300], proc.stdout[:500])
    return proc.stdout


def batch(mode, docs, code=0):
    lines = "".join((d if isinstance(d, str) else json.dumps(d)) + "\n" for d in docs)
    answers = call("batch", mode, raw=lines, code=code).splitlines()
    assert len(answers) == len(docs)
    return [json.loads(a) for a in answers]


def chunk(off, sizes):
    return {"offsets": list(off), "sizes": list(sizes)}


def cells(c):
    return itertools.product(*(range(x, x + size) for x, size in
                               zip(c["offsets"], c["sizes"], strict=True)))


def split(size, rng):
    """A nonuniform guillotine partition, shuffled before assigning index hints."""
    parts = [chunk([0] * len(size), size)]
    for _ in range(rng.randint(0, 6)):
        cuts = [(i, axis) for i, part in enumerate(parts)
                for axis, width in enumerate(part["sizes"]) if width > 1]
        if not cuts:
            break
        idx, axis = rng.choice(cuts)
        src = parts.pop(idx)
        low = chunk(src["offsets"], src["sizes"])
        high = chunk(src["offsets"], src["sizes"])
        width = rng.randrange(1, src["sizes"][axis])
        low["sizes"][axis] = width
        high["sizes"][axis] -= width
        high["offsets"][axis] += width
        parts.extend([low, high])
    rng.shuffle(parts)
    return parts


def layouts(count=360):
    rng = random.Random(20261229)
    for i in range(count):
        dims = i % 6
        size = [rng.randint(1, 5 if dims <= 3 else 3) for _ in range(dims)]
        saved = split(size, rng)
        ranks = [{"chunks": []} for _ in range(rng.randint(1, 4))]
        for part in split(size, rng):
            rng.choice(ranks)["chunks"].append(part)
        yield {"version": 1, "fqn": f"block.{i}.weight", "size": size,
               "saved": saved, "ranks": ranks}


def oracle(doc):
    """Infer each copy from the set of shared absolute cells, retaining both index hints."""
    def index(c, i):
        return {"fqn": doc["fqn"], "offset": c["offsets"], "index": i}

    def make(rank):
        items = []
        for j, dst in enumerate(rank["chunks"]):
            targets = set(cells(dst))
            for i, src in enumerate(doc["saved"]):
                common = targets.intersection(cells(src))
                if not common:
                    continue
                axes = [set(x) for x in zip(*common)]
                starts = [min(axis) for axis in axes]

                def local(c):
                    return [x - y for x, y in zip(starts, c["offsets"], strict=True)]

                items.append({
                    "type": "TENSOR", "storage_index": index(src, i), "dest_index": index(dst, j),
                    "storage_offsets": local(src), "dest_offsets": local(dst),
                    "lengths": [len(axis) for axis in axes],
                })
        return {**rank, "items": items}

    return {**doc, "ranks": [make(rank) for rank in doc["ranks"]]}


def values(doc):
    """Issue an injective signed label to every global coordinate."""
    full = chunk([0] * len(doc["size"]), doc["size"])
    labels = {p: 17 * i - 200 for i, p in enumerate(cells(full))}

    def row(c):
        return [labels[p] for p in cells(c)]

    return {
        "saved_values": [row(c) for c in doc["saved"]],
        "target_values": [row(c) for r in doc["ranks"] for c in r["chunks"]],
    }
