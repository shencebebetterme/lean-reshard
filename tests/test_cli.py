"""Exercise the captured DCP record, independent copy mutations and wire protocol boundaries."""
from __future__ import annotations

from copy import deepcopy
import json
import subprocess

from cases import batch, call, chunk, oracle, ROOT, values

EXAMPLES = ROOT / "examples"
DCP = EXAMPLES / "dcp.json"
LAYOUT = EXAMPLES / "layout.json"
VALUES = EXAMPLES / "values.json"
PLAN = json.loads(DCP.read_text())
DOC = json.loads(LAYOUT.read_text())


def test_examples():
    assert PLAN == oracle(DOC) == json.loads(call("plan", LAYOUT))
    assert json.loads(VALUES.read_text()) == values(DOC)
    assert json.loads(call("check", DCP))["reads"] == 6
    assert json.loads(call("replay", DCP, VALUES))["values_checked"] == 35
    located = json.loads(call("locate", DCP, "4", "4"))
    assert located["rank"] == 1 and located["dest_index"]["index"] == 0
    assert located["storage_index"]["index"] == 1
    assert located["storage_local"] == [1, 4] and located["dest_local"] == [4, 1]
    for cmd, name, reason in [("plan", "gap", "gap"), ("plan", "overlap", "overlap"),
                              ("check", "missing", "missing_read"), ("check", "shifted", "changed_read")]:
        result = json.loads(call(cmd, EXAMPLES / f"{name}.json", code=1))
        assert result["valid"] is False and result["reason"] == reason
        if name in ["gap", "overlap"]:
            assert result["point"] == [2]
        elif name == "shifted":
            assert result["missing"]["storage_offsets"] == [2]
            assert result["unexpected"]["storage_offsets"] == [0]
    for side in ["target_values", "saved_values"]:
        payload = values(DOC)
        payload[side][-1][-1] += 1
        error = json.loads(call("replay", DCP, "-", raw=payload, code=1))
        assert error["reason"] == "value_mismatch" and error["point"] == [4, 6]
        payload[side][0].pop()
        assert json.loads(call("replay", DCP, "-", raw=payload, code=2))["reason"] == "input"


def test_mutations():
    changes = []
    for r, rank in enumerate(PLAN["ranks"]):
        for i in range(len(rank["items"])):
            def mutate():
                d = deepcopy(PLAN)
                changes.append(d)
                return d["ranks"][r]["items"]
            mutate().pop(i)
            copies = mutate()
            copies.append(copies[i])
            for key in ("storage_offsets", "dest_offsets", "lengths"):
                for axis in range(2):
                    mutate()[i][key][axis] += 1
            for index in ("storage_index", "dest_index"):
                mutate()[i][index]["index"] += 1
                mutate()[i][index]["fqn"] += ".other"
                for axis in range(2):
                    mutate()[i][index]["offset"][axis] += 1
    swapped = deepcopy(PLAN)
    a, b = swapped["ranks"][:2]
    a["items"], b["items"] = b["items"], a["items"]
    changes.append(swapped)
    results = batch("check", changes, code=1)
    for result in results:
        assert result["valid"] is False and result["reason"] in {
            "changed_read", "missing_read", "extra_read"}
    assert results[-1]["rank"] == 0
    print(f"Rejected {len(changes)} damaged plans including a whole-rank swap")


def test_input():
    raw = json.dumps(PLAN)
    malformed = [
        PLAN | {"extra": 1}, PLAN | {"version": 2}, PLAN | {"size": [-2, 7]},
        PLAN | {"size": [0, 7]}, PLAN | {"size": [5]}, PLAN | {"size": [1] * 65},
        PLAN | {"fqn": ""}, PLAN | {"fqn": "x" * 1025},
        PLAN | {"ranks": [{"chunks": [], "items": []}] * 513},
        PLAN | {"saved": [chunk([0, 0], [5, 7])] * 513}, DOC,
        raw.replace('"version": 1', '"version": 0, "version": 1'),
        raw.replace('"version": 1', '"vers\\u0069on": 2, "version": 1'),
        raw.replace('"lengths":', '"lengths": [0,0], "lengths":', 1),
        raw.replace('"version": 1', '"version": 1.0'),
        raw.replace('"version": 1', '"version": 1e+100000000'),
        raw.replace('"version": 1', '"version": ' + "1" * 129),
        raw.replace('"TENSOR"', '"BYTE_IO"', 1),
        raw.replace('"index": 0', '"index": null', 1),
        raw.replace('"index": 0', '"index": -1', 1),
        raw.replace('"index": 0', '"index": 0, "unused": 0', 1),
        raw.replace('"lengths": [3, 3]', '"lengths": [3]'),
        raw.replace('"offsets": [0, 0]', '"offsets": [0]'),
        "[1]", "{", "[]" * 10, "[" * 18 + "]" * 18,
    ]
    replies = batch("check", malformed, code=2)
    for case, reply in zip(malformed, replies, strict=True):
        assert reply.get("reason") == "input", (case, reply)
    for coords in [("0",), ("5", "0"), ("-1", "0"), ("0", "0", "0")]:
        call("locate", DCP, *coords, code=2)
    call("plan", DCP, code=2)
    call("batch", "check", raw="", code=2)
    call("check", EXAMPLES / "no-such-file", code=2)
    call("check", DCP, DCP, code=2)
    replies = batch("check", [PLAN, DOC, PLAN], code=2)
    assert [r["valid"] for r in replies] == [True, False, True]
    bad = [DOC | {"saved": [chunk([0, 0], s)]} for s in [[5, 0], [6, 7]]]
    assert all(r["reason"] == "invalid_chunk" for r in batch("plan", bad, code=1))


def test_limits():
    scalar = {"version": 1, "size": [], "fqn": 'α:键"\\🙂',
              "saved": [chunk([], [])], "ranks": [{"chunks": [chunk([], [])]}]}
    assert batch("plan", [scalar])[0] == oracle(scalar)
    big = 10**18
    doc = {"version": 1, "size": [big, big], "fqn": "big",
           "saved": [chunk([0, 0], [big, big])],
           "ranks": [{"chunks": [chunk([0, 0], [big, 1]), chunk([0, 1], [big, big-1])]}]}
    plan = batch("plan", [doc])[0]
    assert batch("check", [plan])[0]["elements"] == big**2
    many = {"version": 1, "fqn": "large", "size": [3] * 20,
            "saved": [chunk([0]*20, [1]*20), chunk([1]*20, [1]*20)],
            "ranks": [{"chunks": [chunk([0]*20, [3]*20)]}]}
    assert "budget" in batch("plan", [many], code=2)[0]["detail"]


def test_kernel_certificate():
    proof = call("emit-lean", DCP)
    assert "theorem recovered" in proof and "decide +kernel" in proof
    altered = proof.replace("#v[5, 7]", "#v[6, 7]", 1)
    for code, valid in [(proof, True), (altered, False)]:
        run = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
                             cwd=ROOT, text=True, input=code, capture_output=True, timeout=120)
        assert (run.returncode == 0) == valid, (run.stdout, run.stderr)
        assert ("Capture.recovered" if valid else "error") in run.stdout
    call("emit-lean", EXAMPLES / "shifted.json", code=1)
    name = 'a"\n#eval 1\n--'
    odd = batch("plan", [DOC | {"fqn": name}])[0]
    assert "#eval" not in call("emit-lean", "-", raw=odd)
    print("Lean kernel accepted the real trace and rejected a changed shape")


if __name__ == "__main__":
    test_examples()
    test_mutations()
    test_input()
    test_limits()
    test_kernel_certificate()
