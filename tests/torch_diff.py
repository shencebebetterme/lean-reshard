"""Compare all emitted read fields with the actual PyTorch planner helper."""
from __future__ import annotations

from dataclasses import asdict
import json

import torch
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata, TensorProperties, TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner_helpers import create_read_items_for_chunk_list

from cases import batch, cells, layouts
from test_oracle import covers, FULL, make


def chunks(records):
    return [ChunkStorageMetadata(torch.Size(c["offsets"]), torch.Size(c["sizes"])) for c in records]


def pytorch_plan(doc):
    md = TensorStorageMetadata(
        properties=TensorProperties(dtype=torch.int64), size=torch.Size(doc["size"]),
        chunks=chunks(doc["saved"]),
    )
    ranks = []
    for rank in doc["ranks"]:
        items = create_read_items_for_chunk_list(doc["fqn"], md, chunks(rank["chunks"]))
        ranks.append({**rank, "items": [dict(asdict(r), type=r.type.name) for r in items]})
    # torch.Size -> JSON arrays, as in the distributed capture.
    return json.loads(json.dumps({**doc, "ranks": ranks}))


if __name__ == "__main__":
    partitions = list(covers(set(cells(FULL))))
    docs = [make(src, dst) for src in partitions for dst in partitions] + list(layouts())
    plans = batch("plan", docs)
    count = 0
    for doc, plan in zip(docs, plans, strict=True):
        reference = pytorch_plan(doc)
        assert plan == reference, (doc, plan, reference)
        count += sum(len(r["items"]) for r in reference["ranks"])
    print(f"PyTorch {torch.__version__}: {len(plans)} plans matched field-for-field, {count} reads")
