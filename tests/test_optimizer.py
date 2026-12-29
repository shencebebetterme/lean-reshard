"""Offline replay, adversarial records and a tampered kernel certificate."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess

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


def kernel(text, good):
    p = subprocess.run(["lake", "env", "lean", "--stdin"], cwd=ROOT, text=True, input=text,
                       capture_output=True, timeout=90)
    if good:
        assert p.returncode == 0 and "ResumeCapture.continued" in p.stdout, p
    else:
        assert p.returncode != 0 and "error" in p.stdout, p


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
    cert = run(GOOD, cmd="emit-lean")
    kernel(cert, True)
    old = GOOD["saved"][0]["cells"][0][1]
    assert str(old) in cert
    kernel(cert.replace(str(old), str(old + 1), 1), False)
    print(f"AdamW replay, {count} mutations, parser boundaries and kernel tamper check passed")


if __name__ == "__main__":
    main()
