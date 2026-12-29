"""Verify an AdamW certificate against the *exact* exported JSON.

The optional certificate is inert bytes. Only regenerated source from the
trusted, locally built resume executable is ever sent to Lean.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RESUME = ROOT / ".lake/build/bin/resume"
LIMIT = 65536


def fields(obj, *keys):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError(f"expected exactly {keys}")
    return [obj[k] for k in keys]


def projection(raw):
    """Decode the wire schema independently to the numeric constructor tree."""
    def distinct(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    def metadata(info):
        name, shape, group, options, step = fields(info, "name", "shape", "group", "options", "step")
        return [list(map(ord, name)), shape, group,
                fields(options, "lr", "beta1", "beta2", "eps", "decay"), step]

    def saved(p):
        info, target, cells = fields(p, "info", "target", "cells")
        return [metadata(info), [fields(t, "rank", "offset", "count") for t in target], cells]

    def loaded(q):
        info, origin, shards = fields(q, "info", "origin", "shards")
        return [metadata(info), list(map(ord, origin)),
                [fields(s, "rank", "offset", "cells") for s in shards]]

    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=distinct)
    profile, world, ps, qs = fields(obj, "profile", "world", "saved", "loaded")
    if profile != "adamw-f32-v1":
        raise ValueError("unsupported profile")
    return [world, list(map(saved, ps)), list(map(loaded, qs))]


def check_binding(raw, source):
    lines = source.decode("utf-8").splitlines()
    if lines.count("-- adamw-f32-v1 utf8-hex " + raw.hex()) != 1:
        raise ValueError("wrong source bytes in regenerated certificate")
    prefix = "def record : Trace := "
    [literal] = [line[len(prefix):] for line in lines if line.startswith(prefix)]
    tree = json.loads(literal.replace("⟨", "[").replace("⟩", "]"))
    # Keep integers distinct from booleans and floats under Python's equality.
    if json.dumps(tree) != json.dumps(projection(raw)):
        raise ValueError("wrong structured record in regenerated certificate")


def fail(detail, code):
    print(json.dumps(dict(valid=False, detail=detail)))
    return code


def verify(trace, certificate):
    with trace.open("rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        return fail("certificate limit: 64 KiB of JSON", 2)
    emitted = subprocess.run([RESUME, "emit-lean", "-"], cwd=ROOT, input=raw,
                             capture_output=True, timeout=30)
    if emitted.returncode in (1, 2):
        return fail(json.loads(emitted.stdout)["detail"], emitted.returncode)
    if emitted.returncode:
        return fail("certificate generation failed", 2)
    source = emitted.stdout
    check_binding(raw, source)
    if certificate is not None:
        with certificate.open("rb") as f:
            if f.read(len(source) + 1) != source:
                return fail("certificate mismatch: expected exact regeneration from this JSON", 1)
    replay = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--stdin"],
                            cwd=ROOT, input=source, capture_output=True, timeout=120)
    if replay.returncode or b"'ResumeCapture.reassembled'" not in replay.stdout:
        sys.stderr.buffer.write(replay.stdout + replay.stderr)
        return fail("Lean kernel replay failed", 2)
    print(json.dumps(dict(valid=True, bytes=len(raw), theorem="ResumeCapture.reassembled")))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("certificate", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        return verify(args.trace, args.certificate)
    except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as e:
        return fail(str(e), 2)


if __name__ == "__main__":
    sys.exit(main())
