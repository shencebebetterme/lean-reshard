"""Independent binary replay, trace mutations, routing checks and kernel certificates."""
from __future__ import annotations

from copy import deepcopy
import itertools
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from cases import ROOT, call, chunk, oracle

HF = ROOT / "examples" / "hf"
INDEX = HF / "model.safetensors.index.json"
TRACE = HF / "restore.json"
MANIFEST = json.loads(INDEX.read_text())
DATA = json.loads(TRACE.read_text())
WIDTH = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8}


def restore(trace=DATA, index=INDEX, *, reason=None, code=None):
    if code is None:
        code = 1 if reason else 0
    answer = json.loads(call("restore", "-", index, raw=trace, code=code))
    assert answer["valid"] == (code == 0)
    if reason:
        assert answer["reason"] == reason, answer
    return answer


def binary_shards():
    descriptors = {}
    for file in HF.glob("*.safetensors"):
        payload = file.read_bytes()
        base = 8 + struct.unpack_from("<Q", payload)[0]
        header = json.loads(payload[8:base])
        assert header.pop("__metadata__") == {"format": "pt"}
        for name, md in header.items():
            start, stop = md["data_offsets"]
            width = WIDTH[md["dtype"]]
            assert stop - start == math.prod(md["shape"]) * width
            assert MANIFEST["weight_map"][name] == file.name
            descriptors[name] = (file, md["shape"], md["dtype"], width, base + start, base + stop)
    assert descriptors.keys() == MANIFEST["weight_map"].keys()
    return descriptors


def test_data():
    result = restore()
    restore(index=HF / "swapped.index.json", reason="index_mismatch")
    assert result["ranks"] == result["shards"] == result["tensors"] == 3
    assert result["reads"] == 9 and result["values_checked"] == 85
    assert result["unique_values"] == 75 and result["bytes_checked"] == 200
    assert result["indexed_tensors"] == 5 and result["indexed_bytes"] == 204
    assert result["skipped"] == ["extra.step", "head.bias"]
    desc = binary_shards()
    for name, mode in DATA["placements"].items():
        file, shape, dtype, width, start, stop = desc[name]
        payload = file.read_bytes()
        coords = itertools.product(*(range(d) for d in shape))
        locations = dict(zip(coords, range(start, stop, width), strict=True))
        label = {p: int.from_bytes(payload[x:x + width], "little") for p, x in locations.items()}
        doc = {"version": 1, "fqn": name, "size": shape, "saved": [chunk([0]*len(shape), shape)],
               "ranks": [{"chunks": r[name]["chunks"]} for r in DATA["ranks"]]}
        exact = oracle(doc)
        for i, rank in enumerate(DATA["ranks"]):
            local = rank[name]
            assert local["items"] == exact["ranks"][i]["items"]
            assert local["file"] == file.name and local["dtype"] == dtype
            if mode == "replicate":
                selected = list(label.values())
            else:
                axis = int(mode[6:])
                span = math.ceil(shape[axis] / DATA["world_size"])
                selected = [v for p, v in label.items() if p[axis] // span == i]
            assert local["bits"] == selected
    print("Verified all six sharded chunks, three replicas and 85 recorded words from physical bytes")


def test_errors():
    def patch(path, value, reason):
        copy = deepcopy(DATA)
        row = copy
        for key in path[:-1]:
            row = row[key]
        row[path[-1]] = value
        return restore(copy, reason=reason)

    base = ["ranks", 0, "embed.weight"]
    patch(base + ["items", 0, "storage_offsets"], [0, 1], "read_mismatch")
    patch(base + ["items", 0, "dest_index", "fqn"], "head.weight", "read_mismatch")
    patch(base + ["items"], [], "read_mismatch")
    patch(base + ["chunks", 0, "sizes"], [7, 3], "placement_mismatch")
    patch(base + ["file"], "model-00002-of-00003.safetensors", "file_mismatch")
    patch(base + ["dtype"], "F16", "dtype_mismatch")
    patch(base + ["bits"], [], "word_count")
    patch(["placements", "head.weight"], "replicate", "placement_mismatch")
    patch(["world_size"], 2, "rank_count")
    patch(["ranks", 1], {}, "request_set")
    patch(["ranks"], DATA["ranks"][::-1], "placement_mismatch")
    # IEEE equality would accept this +0.0 in place of -0.0.
    error = patch(["ranks", 2, "norm.weight", "bits", 0], 0, "word_mismatch")
    assert error["point"] == [0] and error["expected"] == 0x80000000
    assert error["file_offset"] == 192 and error["rank"] == 2
    copy = deepcopy(DATA)
    copy["placements"]["absent"] = "replicate"
    for rank in copy["ranks"]:
        rank["absent"] = rank["norm.weight"]
    restore(copy, reason="missing_weight")
    # Closed field sets, literal integers and canonical shard dimensions.
    for malformed in [DATA | {"version": 1}, DATA | {"extra": 0},
                      DATA | {"placements": DATA["placements"] | {"head.weight": "shard:02"}},
                      DATA | {"placements": DATA["placements"] | {"head.weight": "shard:2"}},
                      TRACE.read_text().replace('"world_size": 3', '"world_size": 2, "world_size": 3')]:
        restore(malformed, reason="input", code=2)


def test_files():
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        for f in HF.glob("*.safetensors"):
            shutil.copy(f, folder / f.name)
        idx = folder / INDEX.name
        bad = deepcopy(MANIFEST)
        bad["metadata"]["total_size"] += 1
        idx.write_text(json.dumps(bad))
        restore(index=idx, reason="index_size")
        for swapped in ["model-00001-of-00003.safetensors", "../elsewhere.safetensors"]:
            bad = deepcopy(MANIFEST)
            bad["weight_map"]["extra.step"] = swapped
            idx.write_text(json.dumps(bad))
            restore(index=idx, reason="index_mismatch")
        shutil.copy(INDEX, idx)
        source = folder / MANIFEST["weight_map"]["head.weight"]
        raw = source.read_bytes()
        assert b"[20,90]" in raw
        for damaged in [raw[:-1], raw + b"x", raw.replace(b"[20,90]", b"[19,89]"),
                        raw.replace(b'"head.weight"', b'"head.bias"  '), b"\xff" * 10]:
            source.write_bytes(damaged)
            restore(index=idx, reason="input", code=2)
        source.unlink()
        restore(index=idx, reason="index_mismatch")
        source.symlink_to(HF / source.name)
        restore(index=idx, reason="input", code=2)
        source.unlink()
        source.write_bytes(raw)

        touched = 0
        for name, (path, _, _, width, start, stop) in binary_shards().items():
            data = bytearray(path.read_bytes())
            dest = folder / path.name
            if name in DATA["placements"]:
                for pos in range(start, stop):
                    data[pos] ^= 1
                    dest.write_bytes(data)
                    error = restore(index=idx, reason="word_mismatch")
                    assert error["fqn"] == name and error["file"] == path.name
                    assert error["file_offset"] == pos - (pos - start) % width
                    assert error["width"] == width
                    data[pos] ^= 1
                    touched += 1
            else:
                # The complete descriptor is checked, but omitted payloads have no bit claims.
                data[start] ^= 1
                dest.write_bytes(data)
                assert restore(index=idx)["valid"]
                data[start] ^= 1
            dest.write_bytes(data)
    assert touched == 160
    print(f"Each of {touched} selected payload bytes changed independently; every error localized")


def test_requests():
    doc = json.loads((ROOT / "examples" / "requests.json").read_text())
    assert oracle(doc) == doc
    assert json.loads(call("requests", "-", raw=doc))["requested_values"] == 10
    assert json.loads(call("check", "-", raw=doc, code=1))["reason"] in {"gap", "overlap"}
    for rank in doc["ranks"]:
        rank["items"].reverse()
    assert json.loads(call("requests", "-", raw=doc))["valid"]
    doc["ranks"][1]["items"].pop()
    assert not json.loads(call("requests", "-", raw=doc, code=1))["valid"]


def test_certificates():
    def verify(code, accepted):
        proc = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
                              cwd=ROOT, input=code, text=True, capture_output=True, timeout=120)
        assert (proc.returncode == 0) == accepted, (proc.stdout[:500], proc.stderr[:500])
        assert ("RestoreEvidence.restoredByte" if accepted else "error") in proc.stdout

    for name in DATA["placements"]:
        code = call("emit-restore", TRACE, INDEX, name)
        verify(code, True)
        if name == "norm.weight":
            assert "#[2147483648," in code
            verify(code.replace("#[2147483648,", "#[0,", 1), False)
    print("Kernel replayed all three restore certificates and rejected a changed sign bit")


if __name__ == "__main__":
    test_data()
    test_errors()
    test_files()
    test_requests()
    test_certificates()
