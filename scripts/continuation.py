"""Check a CPU continuation and issue or verify its byte-bound Lean certificate."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from verify_optimizer import RESUME, ROOT, check_binding, fields

PROFILE = "cpu-dropout-steplr-v1"
INPUT_LIMIT = 128 * 1024
PROOF_LIMIT = 512 * 1024
RNG_BYTES = 5056
HALF = 0x3FE0000000000000
UNIT = 1 << 52


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def integer(text):
    require(text.isascii() and text.isdigit() and len(text) <= 20, "expected unsigned integer")
    return nat(int(text))


def nat(value, limit=1 << 64):
    require(type(value) is int and 0 <= value < limit, f"expected natural number below {limit}")
    return value


def array(values, limit):
    require(type(values) is list and len(values) <= limit, f"expected array of at most {limit} items")
    return values


def vector(values, size, limit=1 << 64):
    return "[" + ",".join(str(nat(x, limit)) for x in array(values, size)) + "]"


def struct(*members):
    return "⟨" + ",".join(map(str, members)) + "⟩"


class InvalidOptimizer(Exception):
    pass


def optimizer_literal(optimizer):
    """Use the existing strict AdamW decoder and compare its numeric tree independently."""
    raw = json.dumps(optimizer, separators=(",", ":")).encode()
    emitted = subprocess.run([RESUME, "emit-lean", "-"], input=raw, cwd=ROOT,
                             capture_output=True, timeout=30)
    if emitted.returncode == 1:
        raise InvalidOptimizer(json.loads(emitted.stdout)["detail"])
    if emitted.returncode == 2:
        raise ValueError(json.loads(emitted.stdout)["detail"])
    require(emitted.returncode == 0, "optimizer decoder failed")
    check_binding(raw, emitted.stdout)
    prefix = "def record : Trace := "
    [literal] = [line[len(prefix):] for line in emitted.stdout.decode().splitlines()
                 if line.startswith(prefix)]
    require(re.fullmatch(r"[0-9, ⟨⟩\[\]]+", literal), "expected numeric optimizer literal")
    return literal


class Decoder:
    """Generate only bounded numeric constructors and locally assigned identifiers."""
    def __init__(self, base):
        require(type(base) is str and len(base) == RNG_BYTES * 2 and
                re.fullmatch("[0-9a-f]+", base), "expected 5056 lowercase hex bytes")
        self.base = bytes.fromhex(base)
        self.tails = {}

    def rng(self, patch):
        state = bytearray(self.base)
        last = -1
        for entry in array(patch, RNG_BYTES):
            index, value = array(entry, 2)
            nat(index, RNG_BYTES)
            nat(value, 256)
            require(last < index and self.base[index] != value, "noncanonical CPU RNG patch")
            state[index] = value
            last = index
        # All bytes, including the internal offset, reach the typed input.
        tail = bytes(state[64:])
        name = self.tails.setdefault(tail, f"tail{len(self.tails)}")
        return struct(hex(int.from_bytes(state[:64], "little")), name)

    def definitions(self):
        for tail, name in self.tails.items():
            blocks = [hex(int.from_bytes(tail[i:i+64], "little")) for i in range(0, len(tail), 64)]
            yield f"def {name} : List Nat := [" + ",".join(blocks) + "]"

    def state(self, x):
        order, cursor, batch, rng, sched = fields(x, "order", "cursor", "batch", "rng", "schedule")
        period, gamma, epoch, calls, initial, rates = fields(
            sched, "period", "gamma", "epoch", "calls", "initial", "rates")
        return struct(vector(order, 64), nat(cursor), nat(batch, 65), self.rng(rng),
                      struct(nat(period), nat(gamma), nat(epoch), nat(calls),
                             vector(initial, 8), vector(rates, 8)))

    def frame(self, x):
        keys = ("ids", "mask", "loss", "gradients", "cells", "steps", "rates", "next_rates",
                "epoch", "calls", "cursor", "rng_in", "rng")
        ids, mask, loss, grad, cells, steps, rates, post, epoch, calls, cursor, incoming, rng = fields(x, *keys)

        def cell(values):
            w, m, v = array(values, 3)
            return struct(nat(w, 2**32), nat(m, 2**32), nat(v, 2**32))

        return struct(vector(ids, 64), vector(mask, 320), nat(loss, 2**32), vector(grad, 64, 2**32),
                      "[" + ",".join(cell(c) for c in array(cells, 64)) + "]",
                      vector(steps, 8, 2**24 + 1), vector(rates, 8), vector(post, 8),
                      nat(epoch), nat(calls), nat(cursor), self.rng(incoming), self.rng(rng))

    def frames(self, xs):
        return "[" + ",\n".join(self.frame(x) for x in array(xs, 8)) + "]"


def normal(rate):
    return UNIT <= rate < 0x7FF0000000000000


def checkpoint_fault(t):
    a, b = t["saved"], t["restored"]
    if sorted(a["order"]) != list(range(len(a["order"]))):
        return "saved sampler is not a permutation"
    if not a["batch"] or a["cursor"] >= len(a["order"]) or a["cursor"] % a["batch"]:
        return "saved sampler cursor or batch size invalid"
    s = a["schedule"]
    if not s["period"] or s["gamma"] != HALF or s["calls"] != s["epoch"] + 1:
        return "invalid StepLR period, gamma or call count"
    saved = [p["info"] for p in t["optimizer"]["saved"]]
    if ({p["group"] for p in saved} != set(range(len(s["rates"]))) or
            any(p["options"]["lr"] != s["rates"][p["group"]] for p in saved)):
        return "StepLR disagrees with AdamW rates"
    if not all(map(normal, s["initial"] + s["rates"])) or s["rates"] != [
            r - s["epoch"] // s["period"] * UNIT for r in s["initial"]]:
        return "invalid StepLR rate history"
    for k, label in (("rng", "CPU RNG state"), ("cursor", "sampler cursor"),
                     ("order", "sampler order"), ("batch", "batch size"), ("schedule", "StepLR state")):
        if a[k] != b[k]:
            return label + " mismatch"
    return None


def history_fault(t, cells, a, frames, draws):
    cursor = a["cursor"]
    s = a["schedule"]
    epoch = s["epoch"]
    rng = a["rng"]
    rates = s["rates"]
    steps = [p["info"]["step"] for p in t["optimizer"]["saved"]]
    for i, f in enumerate(frames, 1):
        ids = a["order"][cursor:cursor + a["batch"]]
        cursor += len(ids)
        epoch += 1
        steps = [x + 1 for x in steps]
        if not ids or f["ids"] != ids or f["cursor"] != cursor:
            return f"step {i}: sample IDs or cursor mismatch"
        if len(f["mask"]) != 5 * len(ids) or any(x > 1 for x in f["mask"]):
            return f"step {i}: invalid dropout mask"
        if f["rng_in"] != rng:
            return f"step {i}: CPU RNG chain mismatch"
        key = (tuple(map(tuple, rng)), len(f["mask"]))
        result = f["mask"], f["rng"]
        if draws.setdefault(key, result) != result:
            return f"step {i}: conflicting dropout draw"
        rng = f["rng"]
        if len(f["gradients"]) != cells or len(f["cells"]) != cells or f["steps"] != steps:
            return f"step {i}: AdamW steps or payload size mismatch"
        if f["rates"] != rates or f["epoch"] != epoch or f["calls"] != epoch + 1:
            return f"step {i}: applied rates or scheduler epoch mismatch"
        if epoch % s["period"] == 0:
            rates = [r - UNIT for r in rates]
            if not all(map(normal, rates)):
                return f"step {i}: rate outside normal range"
        if f["next_rates"] != rates:
            return f"step {i}: post-update rates mismatch"
    if cursor != len(a["order"]):
        return "incomplete reference epoch"
    return None


def observation_fault(t, cells):
    failure = history_fault(t, cells, t["saved"], t["reference"], {})
    if failure:
        return failure
    if len(t["resumed"]) != len(t["reference"]):
        return "different observed step counts"
    for i, (f, g) in enumerate(zip(t["reference"], t["resumed"]), 1):
        for k in sorted(f):
            if f[k] != g[k]:
                return f"step {i}: observed {k} mismatch"
    return None


def update_fault(t):
    """Find two calls inconsistent with any one deterministic scalar AdamW."""
    saved = t["optimizer"]["saved"]
    columns = [p["info"] for p in saved for _ in p["cells"]]
    seen = {}
    for branch in ("reference", "resumed"):
        prior = [c for p in saved for c in p["cells"]]
        for tick, frame in enumerate(t[branch]):
            rows = zip(columns, prior, frame["gradients"], frame["cells"], strict=True)
            for j, (p, (w, m, v), g, (weight, first, second)) in enumerate(rows):
                opt = p["options"]
                b1, b2 = opt["beta1"], opt["beta2"]
                lr = frame["rates"][p["group"]]
                position = f"{branch} step {tick + 1} cell {j}"
                inputs = (w, g, m, v, p["step"] + tick, lr, b1, b2, opt["eps"], opt["decay"])
                for field, key, value in (("exp_avg", (m, g, b1), first),
                                          ("exp_avg_sq", (v, g, b2), second),
                                          ("weight", inputs, weight)):
                    previous, where = seen.setdefault((field, key), (value, position))
                    if previous != value:
                        return f"{position}: conflicting AdamW {field} with {where}"
            prior = frame["cells"]
    return None


def joint_checks(t, cells):
    """For two well-formed histories, check shared draws and scalar updates."""
    draws = {}
    for initial, branch in (("saved", "reference"), ("restored", "resumed")):
        state = t[initial]
        if (checkpoint_fault(dict(t, saved=state, restored=state)) or
                history_fault(t, cells, state, t[branch], draws)):
            return None, False
    conflict = update_fault(t)
    distinct = any(t["reference"][0][k] != t["resumed"][0][k] for k in ("ids", "mask", "next_rates"))
    return conflict, distinct and not conflict


def header(raw):
    return "import Reshard.Continuation\n-- " + PROFILE + " sha256 " + hashlib.sha256(raw).hexdigest() + "\n"


def issue(raw):
    t = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_int=integer,
                   parse_float=integer, parse_constant=integer)
    profile, opt, base, saved, restored, ref, resumed = fields(
        t, "profile", "optimizer", "rng_base", "saved", "restored", "reference", "resumed")
    require(profile == PROFILE, "unsupported profile")
    decoder = Decoder(base)
    literal = struct(optimizer_literal(opt), decoder.state(saved), decoder.state(restored),
                     decoder.frames(ref), decoder.frames(resumed))
    require(saved["rng"] == [], "saved generator must be the RNG base")
    cells = sum(len(p["cells"]) for p in opt["saved"])
    initial = checkpoint_fault(t)
    conflict, distinguish = joint_checks(t, cells)
    detail = initial or observation_fault(t, cells) or conflict
    different = next((i for i, (a, b) in enumerate(zip(ref, resumed), 1)
                      if [c[0] for c in a["cells"]] != [c[0] for c in b["cells"]]), None)
    report = dict(valid=detail is None, optimizer_valid=True, parameters=len(opt["saved"]), cells=cells,
                  steps=len(ref), samples=sum(len(f["ids"]) for f in ref), rng_bytes=RNG_BYTES,
                  dropout_bits=sum(len(f["mask"]) for f in ref), first_weight_mismatch=different)
    lines = [header(raw), "namespace ContinuationReplay", "open Reshard.Continuation",
             "set_option maxRecDepth 32768", "set_option maxHeartbeats 20000000",
             *decoder.definitions(), "def sample : Record := " + literal]
    if detail:
        report["detail"] = detail
        check = "checkpointOK" if initial else "measured"
        lines.extend(["theorem named : Reshard.Optimizer.check sample.optimizer = true := by decide +kernel",
                      "theorem rejected : " + check + " sample = false := by decide +kernel"])
        if different:
            projection = f"[{different - 1}]?.map (fun f => f.cells.map Reshard.Optimizer.Cell.weight)"
            lines.extend([f"theorem diverged : sample.reference{projection} ≠",
                          f"    sample.resumed{projection} := by decide +kernel"])
        if conflict:
            if not initial and ref == resumed:
                lines.extend([
                    "theorem aligned : checkpointOK sample = true ∧ referenceOK sample = true ∧",
                    "    sample.resumed = sample.reference := by decide +kernel",
                ])
            lines.extend([
                "theorem inconsistent : Update.check sample.updates = false := by decide +kernel",
                "theorem impossible : ¬ ∃ a, Update.Realizes a sample.updates :=",
                "  Update.impossible inconsistent",
            ])
        if distinguish:
            lines.extend([
                "theorem plausible : coherent sample = true := by decide +kernel",
                "theorem signals : firstSignal sample.resumed ≠ firstSignal sample.reference :=",
                "  by decide +kernel",
                "theorem divergingRun (e : Engine) :",
                "    distributed sample (jointReplay sample e) 1 ≠",
                "      uninterrupted sample (jointReplay sample e) 1 :=",
                "  distinguish plausible signals e",
            ])
        result = "rejected"
    else:
        lines.extend([
            "theorem checked : checkpointOK sample = true := by decide +kernel",
            "theorem result (e : Engine) (fuel : Nat) :",
            "    distributed sample e fuel = uninterrupted sample e fuel :=",
            "  continuation checked e fuel",
            "theorem baseline : referenceOK sample = true := by decide +kernel",
            "theorem batches (e : Engine) (fuel : Nat) :",
            "    (distributed sample (replay sample e) fuel).map Outcome.event =",
            "      (sample.reference.take fuel).map Observation.event :=",
            "  replay_events checked baseline e fuel",
            "theorem observed : measured sample = true := by decide +kernel",
            "theorem deterministic : Update.Consistent sample.updates := consistent_updates observed",
            "theorem count : sample.updates.length = (sample.reference.length + sample.resumed.length) *",
            "    (sample.optimizer.saved.flatMap Reshard.Optimizer.Parameter.cells).length :=",
            "  update_coverage observed",
            "theorem identical : sample.resumed = sample.reference ∧ sample.reference ≠ [] :=",
            "  recorded observed",
            "theorem suffix : sample.resumed.flatMap Observation.ids =",
            "    sample.saved.order.drop sample.saved.cursor ∧",
            "    (sample.resumed.flatMap Observation.ids).Nodup := coverage checked observed",
        ])
        result = "result"
    lines.extend(["#print axioms " + result, "end ContinuationReplay", ""])
    report["theorem"] = "ContinuationReplay." + result
    source = "\n".join(lines).encode()
    require(len(source) <= PROOF_LIMIT, "certificate too large")
    return source, report


def check(args):
    with args.trace.open("rb") as stream:
        raw = stream.read(INPUT_LIMIT + 1)
    require(len(raw) <= INPUT_LIMIT, "input exceeds 128 KiB")
    supplied = None
    if args.verify:
        with args.verify.open("rb") as stream:
            supplied = stream.read(PROOF_LIMIT + 1)
        require(supplied.startswith(header(raw).encode()), "certificate mismatch")
    source, report = issue(raw)
    require(supplied is None or supplied == source, "certificate mismatch")
    # The submitted file is inert bytes. Only regenerated, bounded source is compiled.
    replay = subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000",
                             "-DwarningAsError=true", "--stdin"], input=source, cwd=ROOT,
                            capture_output=True, timeout=120)
    if replay.returncode or report["theorem"].encode() not in replay.stdout:
        sys.stderr.buffer.write(replay.stdout + replay.stderr)
        raise ValueError("Lean kernel replay failed")
    if args.write:
        with args.write.open("xb") as out:
            out.write(source)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["valid"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", type=Path, help="write a fresh certificate file")
    action.add_argument("--verify", type=Path, help="compare inert bytes and recheck with Lean")
    args = parser.parse_args()
    try:
        return check(args)
    except InvalidOptimizer as exc:
        print(json.dumps(dict(valid=False, optimizer_valid=False, detail=str(exc))))
        return 1
    except (ValueError, KeyError, TypeError, RecursionError, OSError, subprocess.TimeoutExpired) as exc:
        print(json.dumps(dict(valid=False, detail=str(exc))))
        return 2


if __name__ == "__main__":
    sys.exit(main())
