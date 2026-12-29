"""Adversarial, offline stochastic-resume checks with kernel replays."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import continuation as cli

FIXTURES = ROOT / "examples/continuation"
TRACE = FIXTURES / "replay.json"
RAW = TRACE.read_bytes()
SAMPLE = json.loads(RAW)


def encode(t):
    return json.dumps(t, separators=(",", ":")).encode()


def lean(source):
    result = subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000",
                             "-DwarningAsError=true", "--stdin"], cwd=ROOT, input=source,
                            capture_output=True, timeout=180)
    if result.returncode:
        raise AssertionError((result.stdout + result.stderr).decode()[-4000:])
    return result.stdout


class TestContinuation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def invoke(self, status, *args):
        result = subprocess.run([sys.executable, "-S", SCRIPTS / "continuation.py", *args],
                                cwd=self.work, capture_output=True, text=True, timeout=150)
        self.assertEqual(result.returncode, status, result)
        self.assertFalse(result.stderr, result)
        return json.loads(result.stdout)

    def test_real_cpu_cases(self):
        faults = {"cursor": ("sampler cursor", 1), "order": ("sampler order", 1),
                  "rng-drift": ("CPU RNG state", 1), "scheduler": ("StepLR state", 2)}
        for name in ("replay", "reseeded", *faults):
            with self.subTest(name=name):
                trace = FIXTURES / (name + ".json")
                data = json.loads(trace.read_bytes())
                proof = self.work / (name + ".lean")
                status = int(name in faults)
                report = self.invoke(status, trace, "--write", proof)
                self.assertEqual(self.invoke(status, trace, "--verify", proof), report)
                self.assertEqual(report["valid"], status == 0)
                self.assertTrue(report["optimizer_valid"])
                self.assertEqual(report["steps"], 2 if name == "reseeded" else 3)
                self.assertEqual([report[k] for k in ("samples", "dropout_bits", "cells", "rng_bytes")],
                                 [8, 40, 17, 5056])
                if status:
                    tag, step = faults[name]
                    self.assertEqual(report["detail"], tag + " mismatch")
                    self.assertEqual(report["first_weight_mismatch"], step)
                    self.assertIn("theorem diverged", proof.read_text())
                    self.assertIn("theorem divergingRun", proof.read_text())
                    for key in ("saved", "optimizer", "reference", "rng_base"):
                        self.assertEqual(data[key], SAMPLE[key])
                else:
                    self.assertIsNone(report["first_weight_mismatch"])
                    self.assertEqual(data["reference"], data["resumed"])
                    self.assertIn("theorem batches", proof.read_text())
                    self.assertIn("theorem deterministic", proof.read_text())
                    self.assertIn("theorem count", proof.read_text())
        bad = json.loads((FIXTURES / "rng-drift.json").read_bytes())
        a, b = bad["reference"][0], bad["resumed"][0]
        self.assertEqual(sum(x != y for x, y in zip(a["mask"], b["mask"], strict=True)), 10)
        self.assertEqual(sum(x[0] != y[0] for x, y in zip(a["cells"], b["cells"], strict=True)), 17)
        scheduler = json.loads((FIXTURES / "scheduler.json").read_bytes())
        self.assertEqual(scheduler["reference"][0]["cells"], scheduler["resumed"][0]["cells"])

    def test_inert_and_bound(self):
        trace = self.work / "relocated.json"
        trace.write_bytes(RAW)
        proof = self.work / "new.lean"
        other = self.work / "other.lean"
        self.invoke(0, TRACE, "--write", proof)
        original = proof.read_bytes()
        self.invoke(0, trace, "--verify", proof)
        self.invoke(2, trace, "--write", proof)  # no clobber
        self.assertEqual(original, proof.read_bytes())
        trace.write_bytes(RAW + b"\n")
        self.invoke(0, trace, "--write", other)
        self.invoke(0, trace, "--verify", other)
        self.assertNotEqual(original, other.read_bytes())
        for path, candidate in ((trace, proof), (TRACE, other), (FIXTURES / "reseeded.json", proof),
                                (FIXTURES / "rng-drift.json", proof)):
            self.assertEqual(self.invoke(2, path, "--verify", candidate)["detail"], "certificate mismatch")
        marker = self.work / "executed"
        for code in (original[:-1], original + f'\n#eval IO.FS.writeFile "{marker}" "x"\n'.encode(),
                     original.replace(b"continuation checked", b"invalid_rule checked")):
            proof.write_bytes(code)
            self.assertEqual(self.invoke(2, TRACE, "--verify", proof)["detail"], "certificate mismatch")
            self.assertFalse(marker.exists())
            self.assertEqual(proof.read_bytes(), code)

    def test_typed_controls(self):
        source, _ = cli.issue(RAW)
        checks = (ROOT / "tests/Continuation.lean.in").read_bytes()
        log = lean(source + checks)
        self.assertNotIn(b"sorryAx", log)
        self.assertIn(b"Counterfactual.no_resumed_observations", log)

    def test_kernel_rejects_semantic_edits(self):
        # Include coordinated edits. Comparing only the two captures would
        # miss a shared history that skips samples or advances StepLR early.
        rejected = []

        def case(label, edit, scope=("resumed",)):
            t = deepcopy(SAMPLE)
            for k in scope:
                edit(t[k])
            source, report = cli.issue(encode(t))
            self.assertFalse(report["valid"], label)
            self.assertIn(label, report["detail"])
            ns = f"Mutation{len(rejected)}".encode()
            body = source.removeprefix(b"import Reshard.Continuation\n")
            rejected.append(body.replace(b"ContinuationReplay", ns))

        both = ("reference", "resumed")
        initial = ("saved", "restored")
        for key, value, label in (("batch", 0, "batch"), ("cursor", 1, "cursor"),
                                  ("order", [0, 1, 0, 3], "permutation")):
            case(label, lambda a: a.update({key: value}), initial)
        for key, value in (("gamma", 0), ("period", 0), ("calls", 0), ("initial", []), ("rates", [])):
            case("StepLR", lambda a: a["schedule"].update({key: value}), initial)
        case("batch size", lambda a: a.update(batch=2), ("restored",))
        case("CPU RNG state", lambda a: a.update(rng=[[5055, 1]]), ("restored",))
        case("StepLR state", lambda a: a["schedule"].update(period=4), ("restored",))

        for key, label in (("ids", "sample IDs"), ("cursor", "cursor"), ("calls", "epoch"),
                           ("epoch", "epoch"), ("rates", "rates"), ("next_rates", "post-update"),
                           ("steps", "AdamW")):
            def change(fs):
                if isinstance(fs[0][key], list):
                    fs[0][key][0] += 1
                else:
                    fs[0][key] += 1
            case(label, change, both)

        case("invalid dropout mask", lambda fs: fs[0]["mask"].pop(), both)
        case("invalid dropout mask", lambda fs: fs[0]["mask"].__setitem__(1, 2), both)
        case("AdamW", lambda fs: fs[0]["gradients"].pop(), both)
        case("AdamW", lambda fs: fs[0]["cells"].pop(), both)
        case("CPU RNG chain", lambda fs: fs[1].update(rng_in=[]), both)
        case("incomplete", lambda fs: fs.pop(), both)
        case("sample IDs", lambda fs: fs.append(deepcopy(fs[-1])), both)

        def reuse_draw(fs):
            fs[0]["rng"] = []
            fs[1]["rng_in"] = []
        case("conflicting dropout draw", reuse_draw, both)

        for key in ("mask", "gradients", "cells", "loss", "rng"):
            def observe(fs):
                if key == "loss":
                    fs[-1][key] ^= 1
                elif key in ("rng", "cells"):
                    fs[-1][key][0][-1] ^= 1
                else:
                    fs[-1][key][0] ^= 1
            case("observed " + key, observe)
        case("step counts", lambda fs: fs.pop())

        self.assertEqual(len(rejected), 32)
        for i in range(0, len(rejected), 8):
            log = lean(b"import Reshard.Continuation\n" + b"".join(rejected[i:i+8]))
            self.assertEqual(log.count(b".rejected'"), 8)

    def test_deterministic_updates(self):
        """Matching two histories does not justify an impossible scalar transition."""
        both = ("reference", "resumed")
        cases = []
        for slot, field in ((1, "exp_avg"), (2, "exp_avg_sq")):
            # left[0] and skip[0] have different weights but identical
            # incoming moments, beta values and first-step gradients.
            t = deepcopy(SAMPLE)
            for branch in both:
                t[branch][0]["cells"][0][slot] ^= 1
            cases.append((t, f"reference step 1 cell 10: conflicting AdamW {field} "
                             "with reference step 1 cell 0"))

            # The other moment can differ without separating these inputs.
            independent = deepcopy(t)
            independent["optimizer"]["saved"][0]["cells"][0][3-slot] ^= 1
            independent["optimizer"]["loaded"][1]["shards"][0]["cells"][0][3-slot] ^= 1
            cases.append((independent, cases[-1][1]))

            # Reuse a moment and its gradient after StepLR changed the rate.
            t = deepcopy(SAMPLE)
            for branch in both:
                first, second = t[branch][:2]
                first["cells"][3][slot] = t["optimizer"]["saved"][0]["cells"][0][slot]
                second["gradients"][3] = first["gradients"][0]
            cases.append((t, f"reference step 2 cell 3: conflicting AdamW {field} "
                             "with reference step 1 cell 0"))

        # Make two complete inputs to the second step identical. Keep
        # both moments identical and leave their distinct weights in place.
        t = deepcopy(SAMPLE)
        for branch in both:
            first, second = t[branch][:2]
            first["cells"][4] = first["cells"][1].copy()
            second["gradients"][4] = second["gradients"][1]
            second["cells"][4][1:] = second["cells"][1][1:]
        cases.append((t, "reference step 2 cell 4: conflicting AdamW weight with reference step 2 cell 1"))

        for i, (record, detail) in enumerate(cases):
            with self.subTest(detail=detail):
                self.assertEqual(record["reference"], record["resumed"])
                path, proof = self.work / f"fault{i}.json", self.work / f"fault{i}.lean"
                path.write_bytes(encode(record))
                report = self.invoke(1, path, "--write", proof)
                self.assertEqual(report["detail"], detail)
                self.assertTrue(report["optimizer_valid"])
                self.assertIsNone(report["first_weight_mismatch"])
                self.assertIn("theorem impossible", proof.read_text())
                self.assertIn("theorem aligned", proof.read_text())
                if i == 0:
                    self.assertEqual(report, self.invoke(1, path, "--verify", proof))

        # A disagreement between branches also forbids shared arithmetic.
        t = deepcopy(SAMPLE)
        t["resumed"][0]["cells"][0][0] ^= 1
        path, proof = self.work / "cross.json", self.work / "cross.lean"
        path.write_bytes(encode(t))
        self.assertEqual(self.invoke(1, path, "--write", proof)["detail"],
                         "step 1: observed cells mismatch")
        self.assertIn("theorem impossible", proof.read_text())

        # Omitting the scheduler changes the second rate, so the two
        # different second-step weights do not violate determinism.
        scheduler = json.loads((FIXTURES / "scheduler.json").read_bytes())
        left, right = (scheduler[key] for key in both)
        self.assertEqual(left[0]["cells"], right[0]["cells"])
        self.assertEqual(left[1]["gradients"], right[1]["gradients"])
        self.assertNotEqual(left[1]["rates"], right[1]["rates"])
        self.assertNotEqual(left[1]["cells"], right[1]["cells"])
        self.assertIsNone(cli.update_fault(scheduler))

    def test_malformed(self):
        path = self.work / "input.json"
        for data in (b"\xff", b"{" + RAW, b'{"profile":0,' + RAW[1:],
                     RAW + b" " * cli.INPUT_LIMIT, RAW.replace(b'"batch":3', b'"batch":-0'),
                     RAW.replace(b'"batch":3', b'"batch":3.0'), RAW.replace(b'"batch":3', b'"batch":3e0'),
                     RAW.replace(b'"batch":3', b'"batch":true'), RAW.replace(b'"batch":3', b'"batch":NaN')):
            path.write_bytes(data)
            self.invoke(2, path)

        for edit in (lambda t: t.update(extra=1),
                     lambda t: t["saved"].pop("order"),
                     lambda t: t["reference"][0].update(mask=["#eval 1"]),
                     lambda t: t["reference"][0].update(loss=2**32),
                     lambda t: t["resumed"][0].update(cells=[[1, 2]]),
                     lambda t: t.update(rng_base="01"),
                     lambda t: t.update(rng_base=t["rng_base"].upper()),
                     lambda t: t["saved"].update(rng=[[5055, 1]]),
                     lambda t: t["restored"].update(rng=[[5056, 1]]),
                     lambda t: t["restored"].update(rng=[[5055, 0]]),
                     lambda t: t["restored"].update(rng=[[5055, 256]]),
                     lambda t: t["restored"].update(rng=[[5055, 1], [5055, 2]]),
                     lambda t: t["restored"].update(rng=[[5055, 1], [5054, 1]]),
                     lambda t: t["restored"].update(order=list(range(65))),
                     lambda t: t.update(resumed=t["resumed"] * 3)):
            t = deepcopy(SAMPLE)
            edit(t)
            with self.assertRaises(ValueError):
                cli.issue(encode(t))

        bad = deepcopy(SAMPLE)
        bad["optimizer"]["loaded"][0]["origin"] = "wrong"
        path.write_bytes(encode(bad))
        self.assertFalse(self.invoke(1, path)["optimizer_valid"])

    def test_structural_limits(self):
        # A synthetic encoding stress test alongside the real CPU recordings.
        from test_optimizer import extreme
        t = deepcopy(SAMPLE)
        opt = t["optimizer"] = extreme()
        for p in opt["saved"] + opt["loaded"]:
            p["info"]["step"] = 2**24 - 8
        rates = [p["info"]["options"]["lr"] for p in opt["saved"]]
        s = t["saved"]
        s.update(order=list(reversed(range(64))), cursor=0, batch=8)
        s["schedule"].update(period=1, epoch=0, calls=1, initial=rates, rates=rates)
        t["restored"] = deepcopy(s)
        frames = []
        rng = []
        for i in range(8):
            post = [n - cli.UNIT for n in rates]
            next_rng = [[5055, i + 1]]
            frames.append(dict(ids=s["order"][8*i:8*i+8], mask=[0, 1] * 20, loss=2**32-1,
                               gradients=[2**32-1] * 64, cells=[[2**32-1] * 3] * 64,
                               steps=[2**24-7+i] * 8, rates=rates, next_rates=post,
                               epoch=i+1, calls=i+2, cursor=8*(i+1), rng_in=rng, rng=next_rng))
            rates, rng = post, next_rng
        t.update(reference=frames, resumed=frames)
        path = self.work / "limits.json"
        path.write_bytes(encode(t).ljust(cli.INPUT_LIMIT, b" "))
        report = self.invoke(0, path)
        self.assertEqual([report[k] for k in ("parameters", "cells", "samples", "steps")], [8, 64, 64, 8])

    def test_trust_boundary(self):
        # Identical edits to an opaque arithmetic observation cannot be
        # identified from a pair of exports. The byte binding still changes.
        t = deepcopy(SAMPLE)
        for key in ("reference", "resumed"):
            t[key][0]["loss"] ^= 1
            # A final weight whose full input occurs only once per branch
            # has no independent comparison. The test is not an IEEE oracle.
            t[key][-1]["cells"][-1][0] ^= 1
        changed = self.work / "changed.json"
        changed.write_bytes(encode(t))
        proof = self.work / "changed.lean"
        self.invoke(0, changed, "--write", proof)
        self.invoke(2, TRACE, "--verify", proof)


if __name__ == "__main__":
    unittest.main()
