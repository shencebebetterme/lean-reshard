"""Offline replay, adversarial records and a tampered kernel certificate."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".lake/build/bin/resume"
DATA = ROOT / "examples/optimizer"
GOOD = json.loads((DATA / "adam.json").read_text())


def run(doc, code=0, cmd="check"):
    raw = doc if isinstance(doc, str) else json.dumps(doc)
    p = subprocess.run([BIN, cmd, "-"], text=True, input=raw, capture_output=True, timeout=30)
    assert p.returncode == code, (cmd, code, p.returncode, p.stdout[:500], p.stderr[:500])
    if cmd == "emit-lean" and not code:
        return p.stdout
    result = json.loads(p.stdout)
    assert result["valid"] == (code == 0)
    return result


def mutations():
    for slot, label in enumerate(["weight", "exp_avg mismatch", "exp_avg_sq"]):
        for rank in (0, 1):
            d = deepcopy(GOOD)
            d["loaded"][0]["shards"][rank]["cells"][-1][slot] ^= 1
            yield d, label
    for field in ["lr", "beta1", "beta2", "eps", "decay"]:
        d = deepcopy(GOOD)
        d["loaded"][0]["info"]["options"][field] ^= 1
        yield d, "options"
    for field in ["step", "group", "shape"]:
        d = deepcopy(GOOD)
        d["loaded"][0]["info"][field] += [1] if field == "shape" else 1
        yield d, field
    d = deepcopy(GOOD)
    d["loaded"][0]["origin"] = "skip"
    yield d, "came from"
    d = deepcopy(GOOD)
    d["saved"][0]["info"]["name"] = "right"
    yield d, "duplicate"
    d = deepcopy(GOOD)
    d["loaded"][0]["info"]["name"] = "left"
    yield d, "permutation"
    d = deepcopy(GOOD)
    d["loaded"].pop()
    yield d, "permutation"
    d = deepcopy(GOOD)
    d["saved"][0]["info"]["options"]["lr"] ^= 1
    yield d, "inconsistent"
    for field, value in [("rank", 1), ("rank", 2), ("offset", 2), ("offset", 4)]:
        d = deepcopy(GOOD)
        d["loaded"][0]["shards"][1][field] = value
        yield d, "coverage"
    d = deepcopy(GOOD)
    for shard in d["loaded"][0]["shards"]:
        shard["rank"] ^= 1
    yield d, "mapping"
    d = deepcopy(GOOD)
    d["saved"][0]["target"][0]["count"] -= 1
    yield d, "mapping"
    d = json.loads((DATA / "positional.json").read_text())
    for q in d["loaded"]:
        q["origin"] = q["info"]["name"]
    yield d, "exp_avg"
    for field, value in [("lr", 0x7ff0000000000000), ("eps", 0x8000000000000001),
                         ("decay", 0x7ff8000000000000), ("beta1", 0x3ff0000000000000),
                         ("beta2", 0x4000000000000000)]:
        d = deepcopy(GOOD)
        for row in d["saved"] + d["loaded"]:
            row["info"]["options"][field] = value
        yield d, "invalid AdamW options"
    for empty in [0, 1]:
        d = deepcopy(GOOD)
        for row in d["saved"] + d["loaded"]:
            if row["info"]["group"] == empty:
                row["info"]["group"] = 2
        yield d, "group indices"
    d = deepcopy(GOOD)
    d["loaded"][0]["shards"][1]["cells"].clear()
    yield d, "coverage"
    d = deepcopy(GOOD)
    d["loaded"][0]["shards"][1]["cells"].pop()
    yield d, "coverage"
    d = deepcopy(GOOD)
    d["loaded"][0]["info"]["shape"] = [5, 0]
    yield d, "coverage"
    d = deepcopy(GOOD)
    d["saved"][0]["cells"].pop()
    yield d, "length"
    d = deepcopy(GOOD)
    d["saved"][0]["target"][0]["offset"] = 1
    yield d, "mapping"


def kernel(text, good):
    p = subprocess.run(["lake", "env", "lean", "--stdin"], cwd=ROOT, text=True, input=text,
                       capture_output=True, timeout=90)
    if good:
        assert p.returncode == 0 and "ResumeCapture.continued" in p.stdout, p
    else:
        assert p.returncode != 0 and "error" in p.stdout, p


def extreme():
    """Exercise all structural certificate limits and non-BMP FQNs at once."""
    doc = dict(profile=GOOD["profile"], saved=[], loaded=[], world=8)
    for i in range(8):
        info = deepcopy(GOOD["saved"][0]["info"])
        info.update(name=("🧩" * 63) + str(i), shape=[1] * 7 + [8], group=i, step=2**24 - 1)
        cells = GOOD["saved"][0]["cells"] + GOOD["saved"][0]["cells"][:3]
        target = [dict(rank=7-j, offset=j, count=1) for j in range(8)]
        shards = [dict(rank=7-j, offset=j, cells=[v]) for j, v in enumerate(cells)]
        doc["saved"].append(dict(info=info, target=target, cells=cells))
        doc["loaded"].insert(0, dict(info=info, origin=info["name"], shards=shards))
    return doc


def verify_input(raw, cert, code=0, reason=""):
    with TemporaryDirectory() as tmp:
        trace = Path(tmp) / "capture.json"
        trace.write_bytes(raw)
        args = [sys.executable, ROOT / "scripts/verify_optimizer.py", trace]
        if cert is not None:
            proof = Path(tmp) / "capture.lean"
            proof.write_bytes(cert)
            args.append(proof)
        p = subprocess.run(args, capture_output=True, timeout=150)
        assert p.returncode == code, (p.returncode, p.stdout[:500], p.stderr[:500])
        result = json.loads(p.stdout)
        assert result["valid"] == (code == 0)
        if code:
            assert reason in result["detail"], result
        else:
            assert result["bytes"] == len(raw) and result["theorem"] == "ResumeCapture.reassembled"


def certificate_binding():
    raw = (DATA / "adam.json").read_bytes()
    cert = run(raw.decode(), cmd="emit-lean").encode()
    verify_input(raw, cert)
    verify_input(raw + b"\n", cert, 1, "certificate mismatch")
    verify_input(raw, cert + b'\n#eval IO.println "untrusted"\n', 1, "certificate mismatch")
    verify_input(raw, cert[:-1], 1, "certificate mismatch")
    verify_input((DATA / "positional.json").read_bytes(), cert, 1, "came from")
    verify_input(b"{}", cert, 2, "expected")
    # A coherent change on BOTH sides proves a true claim about a different
    # input, even when the original JSON comment remains unchanged.
    old = str(GOOD["saved"][0]["cells"][0][1]).encode()
    both = cert.replace(old, str(int(old) + 1).encode())
    kernel(both.decode(), True)
    verify_input(raw, both, 1, "certificate mismatch")
    # Dropping a parameter from both lists is undetectable from an untrusted
    # standalone trace. It must never substitute for the original export.
    cut = deepcopy(GOOD)
    cut["saved"].pop()
    cut["loaded"].pop()
    different = run(cut, cmd="emit-lean").encode()
    verify_input(raw, different, 1, "certificate mismatch")
    verify_input(json.dumps(extreme()).encode(), None)
    large = raw.ljust(65536, b" ")
    verify_input(large, None)
    verify_input(large + b" ", None, 2, "limit")
    run((large + b" ").decode(), 2, "emit-lean")


def main():
    assert run(GOOD)["cells"] == 17
    run(dict(GOOD, loaded=GOOD["loaded"][::-1]))
    bad = (DATA / "positional.json").read_text()
    for cmd in ["check", "emit-lean"]:
        assert "right: optimizer state came from left" in run(bad, 1, cmd)["detail"]
    for count, (doc, reason) in enumerate(mutations(), 1):
        assert reason in run(doc, 1)["detail"], reason
    for raw in [dict(GOOD, world=-1), dict(GOOD, world=2.0), dict(GOOD, extra=True),
                dict(GOOD, profile="unknown"), '{"world": 2,' + json.dumps(GOOD)[1:]]:
        run(raw, 2)
    for k, n in [("step", 2**24), ("name", "")]:
        doc = deepcopy(GOOD)
        doc["loaded"][0]["info"][k] = n
        run(doc, 2)
    for n in (-1, 2**32):
        doc = deepcopy(GOOD)
        doc["saved"][0]["cells"][0][0] = n
        run(doc, 2)
    doc = deepcopy(GOOD)
    doc["saved"][0]["info"]["options"]["decay"] = 2**64
    run(doc, 2)
    # A lone surrogate and the literal replacement character used to collide.
    bad = json.dumps(GOOD).replace('"left"', r'"\ud801"', 1).replace('"left"', r'"\ud802"')
    run(bad, 2)
    run(json.dumps(GOOD).replace('"left"', r'"\ufffd"'), 2)
    for key in list(GOOD["loaded"][0]["info"]):
        doc = deepcopy(GOOD)
        del doc["loaded"][0]["info"][key]
        run(doc, 2)
    for key in list(GOOD["loaded"][0]["info"]["options"]):
        doc = deepcopy(GOOD)
        del doc["loaded"][0]["info"]["options"][key]
        run(doc, 2)
    for key in ("rank", "offset", "cells"):
        doc = deepcopy(GOOD)
        del doc["loaded"][0]["shards"][0][key]
        run(doc, 2)
    run(dict(GOOD, world=0), 1)
    cert = run(GOOD, cmd="emit-lean")
    kernel(cert, True)
    old = GOOD["saved"][0]["cells"][0][1]
    assert str(old) in cert
    kernel(cert.replace(str(old), str(old + 1), 1), False)
    certificate_binding()
    print(f"AdamW replay, {count} mutations, parser boundaries, kernel and byte binding passed")


if __name__ == "__main__":
    main()
