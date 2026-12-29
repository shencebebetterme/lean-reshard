"""Exhaustive small layouts, random ranks, independent per-cell replay and counterexamples."""
from __future__ import annotations

from collections import Counter
import itertools
import json
from math import prod
from pathlib import Path
import tempfile

from cases import batch, call, cells, chunk, layouts, oracle, values

SIZE = (2, 3)
FULL = chunk((0, 0), SIZE)
RECTS = [chunk((r, c), (h, w)) for r in range(2) for c in range(3)
         for h in range(1, 3-r) for w in range(1, 4-c)]
assert len(RECTS) == 18


def make(src, dst):
    return {"version": 1, "size": list(SIZE), "fqn": "w", "saved": list(src),
            "ranks": [{"chunks": list(dst)}]}


def check_invalid_and_valid():
    count = accepted = 0
    for k in range(5):
        docs, specs = [], []
        for parts in itertools.combinations_with_replacement(RECTS, k):
            cover = Counter(p for c in parts for p in cells(c))
            docs.extend([make(parts, [FULL]), make([FULL], parts)])
            specs.extend([("saved", cover), ("target", cover)])
        results = batch("plan", docs, code=1)
        for doc, (side, cover), result in zip(docs, specs, results, strict=True):
            count += 1
            if all(cover[p] == 1 for p in cells(FULL)):
                assert result == oracle(doc)
                accepted += 1
            else:
                assert result["valid"] is False and result["layout"] == side
                witness = tuple(result["point"])
                assert witness in set(cells(FULL))
                actual = cover[witness]
                assert actual != 1 and result["multiplicity"] == actual
                assert result["reason"] == ("gap" if actual == 0 else "overlap")
    print(f"2×3 layouts including repetitions, up to 4 rectangles: {count} cases, "
          f"{accepted} accepted, {count-accepted} rejection witnesses verified")


def covers(remaining):
    if not remaining:
        yield []
        return
    first = min(remaining)
    for c in RECTS:
        area = set(cells(c))
        if first in area and area <= remaining:
            for rest in covers(remaining - area):
                yield [c, *rest]


def test_positive():
    parts = list(covers(set(cells(FULL))))
    docs = [make(src, dst) for src in parts for dst in parts]
    random_docs = list(layouts())
    docs += random_docs
    plans = batch("plan", docs)
    total = 0
    for doc, result in zip(docs, plans, strict=True):
        assert result == oracle(doc), doc
        for rank in result["ranks"]:
            rank["items"].reverse()
            total += len(rank["items"])
    for result, doc in zip(batch("check", plans), docs, strict=True):
        assert result["valid"] is True and result["elements"] == prod(doc["size"])
    print(f"All {len(parts)}² source/target tilings plus {len(random_docs)} rank-0…5 cases: "
          f"{total} exact read items and {len(docs)} reordered plans")

    # Sample six batches of tensor orders 0 to 5, including empty processes and scalars.
    with tempfile.TemporaryDirectory() as td:
        file = Path(td) / "plan.json"
        subset = [plans[-len(random_docs)+i] for i in range(36)]
        for plan in subset:
            file.write_text(json.dumps(plan), encoding="utf-8")
            result = json.loads(call("replay", file, "-", raw=values(plan)))
            assert result["values_checked"] == prod(plan["size"])
    print(f"Rank-local numeric replays: {len(subset)} independently labelled tensors")


if __name__ == "__main__":
    check_invalid_and_valid()
    test_positive()
