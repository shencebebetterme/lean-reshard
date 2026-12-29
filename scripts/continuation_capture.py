"""Record real PyTorch dropout, shuffled batches and StepLR after a named DCP load."""
import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import torch

from optimizer_capture import (ROOT, NAMES, LocalOptimizer, Tiny, loader_input, local_shards,
                               observed_origins, optimizer, project, require,
                               set_optimizer_state_dict, snapshot, word, words)

OUT = ROOT / "examples/continuation"
PROFILE = "cpu-dropout-steplr-v1"
ORDER = ("right", "left", "skip")


@dataclass
class Sampler:
    """Materialize one RandomSampler epoch. The offset counts consumed examples."""
    order: list[int]
    batch: int
    cursor: int = 0

    def take(self):
        ids = self.order[self.cursor:self.cursor + self.batch]
        self.cursor += len(ids)
        return ids


def rng_bytes():
    state = torch.get_rng_state()
    require(state.dtype == torch.uint8 and state.shape == (5056,), "unexpected CPU generator")
    return bytes(state.tolist())


def delta(base):
    """Losslessly retain all 5,056 bytes, storing only changes from the saved state."""
    return [[i, x] for i, (x, y) in enumerate(zip(rng_bytes(), base, strict=True)) if x != y]


def scheduler(s):
    d = s.state_dict()
    require(type(s) is torch.optim.lr_scheduler.StepLR and
            set(d) == {"step_size", "gamma", "last_epoch", "base_lrs", "_last_lr", "_step_count",
                       "_is_initial", "_get_lr_called_within_step"} and
            d["_is_initial"] is False and d["_get_lr_called_within_step"] is False,
            "unsupported scheduler state")
    groups = s.optimizer.param_groups
    require(d["base_lrs"] == [g["initial_lr"] for g in groups] and
            d["_last_lr"] == [g["lr"] for g in groups], "scheduler disagrees with optimizer")
    return dict(period=d["step_size"], gamma=word(d["gamma"]), epoch=d["last_epoch"],
                calls=d["_step_count"], initial=list(map(word, d["base_lrs"])),
                rates=list(map(word, d["_last_lr"])))


def state(order, sched, base):
    return dict(order=order.order.copy(), cursor=order.cursor, batch=order.batch,
                rng=delta(base), schedule=scheduler(sched))


def update(data, order, model, sched, workers, base):
    ids = order.take()
    require(ids and model.training, "training batch expected")
    x = data[ids]
    rates = scheduler(sched)["rates"]
    sched.optimizer.zero_grad(set_to_none=True)
    # Inputs are strictly positive, so the actual dropout mask is observable.
    incoming = delta(base) if base is not None else []
    dropped = torch.nn.functional.dropout(x, p=0.5, training=model.training)
    rng = rng_bytes()
    mask = dropped.ne(0)
    require(bool((x > 0).all()) and torch.equal(dropped, 2 * x * mask), "dropout scaling")
    loss = model(dropped)
    loss.backward()
    sched.optimizer.step()
    sched.step()
    after = scheduler(sched)
    for worker, local in workers:
        worker.step(model)
        local.step()
        require(scheduler(local) == after, "worker schedule diverged")
    require(rng_bytes() == rng, "unexpected random draw outside dropout")
    if base is None:
        return None
    actual = snapshot(model, sched.optimizer, scheduled=True)
    if workers:
        local_shards(actual, [w for w, _ in workers], scheduled=True)
    require(rng_bytes() == rng, "reading state advanced the generator")
    rows = {r["info"]["name"]: r for r in actual}
    # The optimizer may enumerate names in the opposite order after a DCP restore.
    names = (*NAMES, "bias")
    require(set(rows) == set(names), "unexpected model parameter")
    return dict(ids=ids, mask=mask.flatten().int().tolist(), loss=words(loss)[0],
                gradients=[v for n in names for v in words(model.get_parameter(n).grad)],
                cells=[c for n in names for c in rows[n]["cells"]],
                steps=[rows[n]["info"]["step"] for n in names],
                rates=rates, next_rates=after["rates"], epoch=after["epoch"], calls=after["calls"],
                cursor=order.cursor, rng_in=incoming, rng=delta(base))


def epoch(data, order, model, sched, workers, base):
    frames = []
    while order.cursor < len(order.order):
        frames.append(update(data, order, model, sched, workers, base))
    return frames


def step_lr(opt, period):
    return torch.optim.lr_scheduler.StepLR(opt, step_size=period, gamma=0.5)


def run(seed, size, batch, fault=None, *, warmup=1, period=2):
    torch.manual_seed(seed)
    data = torch.arange(1, size * 5 + 1, dtype=torch.float32).reshape(size, 5) / 32
    generator = torch.Generator().manual_seed(seed + 1)
    order = Sampler(list(torch.utils.data.RandomSampler(data, generator=generator)), batch)
    model = Tiny()
    opt = optimizer(model, NAMES)
    sched = step_lr(opt, period)
    for _ in range(warmup):
        update(data, order, model, sched, [], None)

    # Snapshot a frozen checkpoint before the original branch takes a single
    # additional step. DCP keeps references, so clone all mutable tensors.
    base = rng_bytes()
    saved = state(order, sched, base)
    before = snapshot(model, opt, scheduled=True)
    require([p["info"]["name"] for p in before] == [*NAMES, "bias"], "unexpected saved order")
    params = deepcopy(model.state_dict())
    payload, owners = loader_input(model, opt, named=True)
    scheduling = deepcopy(sched.state_dict())
    resumed_order = deepcopy(order)
    require(rng_bytes() == base, "saving advanced the generator")
    reference = epoch(data, order, model, sched, [], base)

    restored = Tiny()
    restored.load_state_dict(params)
    loaded = optimizer(restored, ORDER)
    resumed = step_lr(loaded, period)
    set_optimizer_state_dict(restored, loaded, payload)
    if fault != "scheduler":
        resumed.load_state_dict(scheduling)
    origins = observed_origins(restored, loaded, owners)
    after = snapshot(restored, loaded, scheduled=True)
    workers = []
    for rank in range(2):
        worker = LocalOptimizer(restored, loaded, rank)
        local = step_lr(worker.opt, period)
        local.load_state_dict(deepcopy(resumed.state_dict()))
        workers.append((worker, local))
    trace = project(before, after, origins, [w for w, _ in workers], scheduled=True)
    # This check must succeed even in the four deliberately faulty runs.
    proc = subprocess.run([ROOT / ".lake/build/bin/resume", "check", "-"],
                          input=json.dumps(trace), capture_output=True, text=True, timeout=30)
    require(proc.returncode == 0, proc.stdout)
    torch.set_rng_state(torch.tensor(list(base), dtype=torch.uint8))
    if fault == "rng-drift":
        torch.rand(1)  # a single stray draw between restore and the first forward
    elif fault == "cursor":
        resumed_order.cursor = 0
    elif fault == "order":
        i = resumed_order.cursor
        resumed_order.order[i:i + 2] = reversed(resumed_order.order[i:i + 2])
    recovered = state(resumed_order, resumed, base)
    frames = epoch(data, resumed_order, restored, resumed, workers, base)
    record = dict(profile=PROFILE, optimizer=trace, rng_base=base.hex(), saved=saved,
                  restored=recovered, reference=reference, resumed=frames)
    changed = [i + 1 for i, (a, b) in enumerate(zip(reference, frames))
               if [x[0] for x in a["cells"]] != [x[0] for x in b["cells"]]]
    require((saved == recovered and frames == reference) == (fault is None) and
            bool(changed) == (fault is not None), f"unexpected replay result for {fault}")
    if fault == "scheduler":
        require(changed[0] == 2 and frames[0]["cells"] == reference[0]["cells"],
                "expected delayed StepLR divergence")
    if fault == "rng-drift":
        require(frames[0]["mask"] != reference[0]["mask"], "expected different dropout")
    return record, dict(steps=len(frames), firstDifferentWeights=changed[0] if changed else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write a fresh directory instead of comparing fixtures")
    args = parser.parse_args()
    require(torch.__version__ == "2.10.0+cpu", "install requirements-torch.txt")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.out:
        args.out.mkdir()
    reports = {}
    for case in ("replay", "reseeded", "rng-drift", "cursor", "order", "scheduler"):
        if case == "reseeded":
            record, report = run(821, 12, 4)
        else:
            record, report = run(314, 11, 3, None if case == "replay" else case)
            if case == "replay":
                expected = record
            else:
                require(all(expected[k] == record[k] for k in ("optimizer", "saved", "reference", "rng_base")),
                        "control differs before restore")
        raw = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
        path = (args.out or OUT) / (case + ".json")
        if args.out:
            with path.open("xb") as output:
                output.write(raw)
        else:
            require(path.read_bytes() == raw, f"capture changed: {case}")
        reports[case] = report
    print(json.dumps(dict(torch=torch.__version__, cases=reports), sort_keys=True))


if __name__ == "__main__":
    main()
