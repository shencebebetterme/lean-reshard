"""Vary checkpoint boundaries, StepLR phases and tail shapes on CPU."""
import json
from pathlib import Path
import struct
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from continuation_capture import OUT, require, rng_bytes, run, word


def decode_rng(data, patch):
    value = bytearray.fromhex(data["rng_base"])
    for i, x in patch:
        value[i] = x
    return bytes(value)


def rate(x):
    return struct.unpack("<d", struct.pack("<Q", x))[0]


def verify_controls(record):
    """Replay each draw directly from its incoming bytes in a fresh RNG scope."""
    total = 0
    with torch.random.fork_rng(devices=[]):
        for start, key in (("saved", "reference"), ("restored", "resumed")):
            s = record[start]["schedule"]
            for frame in record[key]:
                state = decode_rng(record, frame["rng_in"])
                torch.set_rng_state(torch.tensor(list(state), dtype=torch.uint8))
                x = torch.ones(len(frame["ids"]), 5)
                dropped = torch.nn.functional.dropout(x, p=0.5, training=True)
                require(dropped.ne(0).int().flatten().tolist() == frame["mask"], "wrong dropout mask")
                require(rng_bytes() == decode_rng(record, frame["rng"]), "wrong next generator")
                gamma = 0.5 if frame["epoch"] % s["period"] == 0 else 1.0
                actual = [word(rate(x) * gamma) for x in frame["rates"]]
                require(frame["next_rates"] == actual, "StepLR disagrees with binary64 multiplication")
                total += 1
    return total


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from tempfile import TemporaryDirectory
    draws = sum(verify_controls(json.loads(path.read_bytes())) for path in sorted(OUT.glob("*.json")))
    steps = cases = 0
    with TemporaryDirectory() as tmp:
        trace = Path(tmp) / "capture.json"
        for batch, warmup in ((1, 2), (2, 1), (3, 4), (5, 3)):
            for period in (1, 2, 5):
                cases += 1
                size = batch * (warmup + period) + (period % batch)
                record, _ = run(1000 + cases, size, batch, period=period, warmup=warmup)
                draws += verify_controls(record)
                steps += len(record["reference"])
                trace.write_text(json.dumps(record))
                proc = subprocess.run([sys.executable, "-S", ROOT / "scripts/continuation.py", trace],
                                      cwd=ROOT, capture_output=True, text=True, timeout=150)
                require(proc.returncode == 0 and json.loads(proc.stdout)["valid"], proc)
    print(f"{cases} additional checkpoints, {steps} restored steps. "
          f"{draws} dropout draws replayed from exact CPU states including committed cases.")


if __name__ == "__main__":
    main()
