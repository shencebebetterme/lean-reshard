"""Capture CPU AdamW after a real DCP named or positional restore. No pickle input."""
import argparse
from copy import deepcopy
import itertools
import json
from pathlib import Path
import struct
import subprocess

import torch
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples/optimizer"
NAMES = ("left", "right", "skip")
SLOTS = {"step", "exp_avg", "exp_avg_sq"}
DISABLED = {"amsgrad", "maximize", "foreach", "fused", "capturable", "differentiable"}
GROUP_KEYS = DISABLED | {"params", "decoupled_weight_decay", "lr", "betas", "eps", "weight_decay"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for i, name in enumerate(NAMES):
            tensor = torch.arange(1, 6, dtype=torch.float32) * (i + 1) / 16
            self.register_parameter(name, torch.nn.Parameter(tensor))
        self.bias = torch.nn.Parameter(torch.tensor([0.25, -0.125]))

    def forward(self, x, warmup=False):
        y = self.left * x + self.right * x.square() + self.bias.sum()
        if not warmup:
            y = y + self.skip * x.flip(0)
        return y.square().mean()


def optimizer(model, order):
    return torch.optim.AdamW([
        dict(params=[getattr(model, n) for n in order], lr=0.01, weight_decay=0.02),
        dict(params=[model.bias], lr=0.003, betas=(0.8, 0.98)),
    ], foreach=False, fused=False)


def step(model, opt, iteration):
    opt.zero_grad(set_to_none=True)
    x = torch.arange(1, 6, dtype=torch.float32) / 8 + iteration / 16
    model(x, warmup=iteration == 0).backward()
    opt.step()


def word(f):
    return struct.unpack("<Q", struct.pack("<d", f))[0]


def words(t):
    require(t.dtype == torch.float32 and t.device.type == "cpu", "expected CPU float32")
    return [v & 0xffffffff for v in t.detach().flatten().view(torch.int32).tolist()]


def inventory(model, opt):
    """Check the model and live optimizer before DCP can initialize missing state."""
    require(type(opt) is torch.optim.AdamW, "expected AdamW")
    params = dict(model.named_parameters(remove_duplicate=False))
    names = {id(p): name for name, p in params.items()}
    ids = [id(p) for group in opt.param_groups for p in group["params"]]
    require(len(names) == len(params) == len(ids) and set(names) == set(ids),
            "expected every model parameter exactly once in the optimizer")
    require(set(map(id, opt.state)) == set(names), "missing or unexpected optimizer state")
    storage = set()
    for name, p in params.items():
        require(set(opt.state[p]) == SLOTS, f"{name}: unexpected state slots")
        for t in (p, *opt.state[p].values()):
            require(isinstance(t, torch.Tensor) and t.dtype == torch.float32
                    and t.device.type == "cpu" and t.numel() > 0, f"{name}: expected CPU float32")
            address = t.untyped_storage().data_ptr()
            require(address not in storage, f"{name}: shared storage")
            storage.add(address)
    return params, names


def snapshot(model, opt, *, scheduled=False):
    params, names = inventory(model, opt)
    export = get_optimizer_state_dict(model, opt)
    require(set(export) == {"state", "param_groups"} and set(export["state"]) == set(params),
            "DCP state keys differ from model parameters")
    rows = []
    for idx, (g, live) in enumerate(zip(export["param_groups"], opt.param_groups, strict=True)):
        group_keys = GROUP_KEYS | {"initial_lr"} if scheduled else GROUP_KEYS
        require(set(g) == set(live) == group_keys and g["decoupled_weight_decay"] is True
                and all(g[k] is False for k in DISABLED), "unsupported optimizer group")
        require(g["params"] and g["params"] == [names[id(p)] for p in live["params"]],
                "DCP parameter group differs from live optimizer")
        require(all(g[k] == live[k] for k in group_keys - {"params"}) and len(g["betas"]) == 2,
                "DCP options differ from live optimizer")
        require(all(type(x) is float for x in (g["lr"], *g["betas"], g["eps"], g["weight_decay"])),
                "expected binary64 options")
        options = dict(lr=word(g["lr"]), beta1=word(g["betas"][0]), beta2=word(g["betas"][1]),
                       eps=word(g["eps"]), decay=word(g["weight_decay"]))
        for name in g["params"]:
            tensor = params[name]
            state = export["state"][name]
            require(set(state) == SLOTS and all(state[k] is opt.state[tensor][k] for k in SLOTS),
                    f"{name}: DCP state differs from live optimizer")
            require(tensor.shape == state["exp_avg"].shape == state["exp_avg_sq"].shape,
                    f"{name}: wrong moment shape")
            require(state["step"].ndim == 0, f"{name}: expected a scalar step")
            count = state["step"].item()
            require(count.is_integer() and 0 <= count < 2**24, f"{name}: invalid step")
            info = dict(name=name, shape=list(tensor.shape), group=idx, options=options, step=int(count))
            cells = [list(x) for x in zip(words(tensor), words(state["exp_avg"]),
                                          words(state["exp_avg_sq"]), strict=True)]
            rows.append(dict(info=info, cells=cells))
    return rows


def loader_input(model, opt, named):
    """Link loader tensors to actual source parameters, even for positional IDs."""
    exported = get_optimizer_state_dict(model, opt) if named else opt.state_dict()
    memo = {}
    payload = deepcopy(exported, memo)
    # Keep strong references across load. The pinned CPU loaders retain the
    # supplied tensors. Do not infer identity from an FQN or equality of values.
    owners = {}
    for name, p in model.named_parameters():
        for slot, value in opt.state[p].items():
            copied = memo.get(id(value))
            require(copied is not None and id(copied) not in owners,
                    f"{name}.{slot}: unresolved source")
            owners[id(copied)] = (copied, name, slot)
    return payload, owners


def observed_origins(model, opt, owners):
    params, _ = inventory(model, opt)
    origins = {}
    seen = set()
    for name, p in params.items():
        sources = set()
        for slot, value in opt.state[p].items():
            owner = owners.get(id(value))
            require(owner is not None and owner[0] is value and owner[2] == slot,
                    f"{name}.{slot}: unobserved tensor or wrong slot")
            sources.add(owner[1])
            seen.add(id(value))
        require(len(sources) == 1, f"{name}: mixed state origins")
        origins[name] = sources.pop()
    require(seen == set(owners), "missing optimizer source")
    return origins


class LocalOptimizer:
    """One logical rank with separate CPU weights, state and AdamW instance."""
    def __init__(self, model, opt, rank):
        self.rank = rank
        self.model = torch.nn.Module()
        self.offsets = {}
        params, names = inventory(model, opt)
        states = {}
        for name, p in params.items():
            def part(t):
                flat = t.detach().flatten()
                view = torch.tensor_split(flat, 2)[1 - rank]
                offset = view.storage_offset() - flat.storage_offset()
                require(offset == self.offsets.setdefault(name, offset),
                        f"{name}: inconsistent moment offset")
                return view.clone()

            local = torch.nn.Parameter(part(p))
            self.model.register_parameter(name, local)
            states[local] = {k: t.clone() if k == "step" else part(t)
                             for k, t in opt.state[p].items()}
        groups = [dict(g, params=[self.model.get_parameter(names[id(p)]) for p in g["params"]])
                  for g in opt.param_groups]
        self.opt = torch.optim.AdamW(groups, foreach=False, fused=False)
        self.opt.state.update(states)

    def step(self, model):
        for name, p in self.model.named_parameters():
            grad = model.get_parameter(name).grad
            require(grad is not None and not grad.is_sparse, f"{name}: missing dense gradient")
            p.grad = grad.flatten().narrow(0, self.offsets[name], p.numel()).clone()
        self.opt.step()


def local_shards(dense, workers, *, scheduled=False):
    """Cross-check local DCP exports against the dense model, before or after a step."""
    full = {r["info"]["name"]: r for r in dense}
    shards = {k: [] for k in full}
    for worker in workers:
        for row in snapshot(worker.model, worker.opt, scheduled=scheduled):
            name = row["info"]["name"]
            cells = row["cells"]
            require(row["info"] == dict(full[name]["info"], shape=[len(cells)]),
                    f"{name}: local metadata mismatch")
            shards[name].append(dict(rank=worker.rank, offset=worker.offsets[name], cells=cells))
    for name, parts in shards.items():
        parts.sort(key=lambda s: s["offset"])
        require([c for s in parts for c in s["cells"]] == full[name]["cells"],
                f"{name}: local payload mismatch")
    return shards


def project(before, after, origins, workers, *, scheduled=False):
    # Intended layout and local observations are separate projections.
    saved, loaded = [], []
    for row in before:
        n = len(row["cells"])
        cut = (n + 1) // 2
        target = [dict(rank=1, offset=0, count=cut), dict(rank=0, offset=cut, count=n-cut)]
        saved.append(dict(**row, target=target))
    shards = local_shards(after, workers, scheduled=scheduled)
    for row in after:
        name = row["info"]["name"]
        loaded.append(dict(info=row["info"], origin=origins[name], shards=shards[name]))
    return dict(profile="adamw-f32-v1", world=2, saved=saved, loaded=loaded)


def run(order, named):
    ref = Tiny()
    opt = optimizer(ref, NAMES)
    for i in range(3):
        step(ref, opt, i)
    before = snapshot(ref, opt)
    model = Tiny()
    model.load_state_dict(ref.state_dict())
    restored = optimizer(model, order)
    payload, owners = loader_input(ref, opt, named)
    if named:
        set_optimizer_state_dict(model, restored, payload)
    else:
        restored.load_state_dict(payload)
    origins = observed_origins(model, restored, owners)
    after = snapshot(model, restored)
    workers = [LocalOptimizer(model, restored, rank) for rank in range(2)]
    trace = project(before, after, origins, workers)
    step(ref, opt, 3)
    step(model, restored, 3)
    for worker in workers:
        worker.step(model)
    reference = {row["info"]["name"]: row for row in snapshot(ref, opt)}
    actual = {row["info"]["name"]: row for row in snapshot(model, restored)}
    local_shards(actual.values(), workers)
    changed = [k for k in reference if any(x[0] != y[0] for x, y in
               zip(reference[k]["cells"], actual[k]["cells"], strict=True))]
    expected = named or order == NAMES
    require((actual == reference) == expected and bool(changed) != expected,
            f"unexpected continuation: {order} named={named} changed={changed}")
    return trace, changed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="refresh checked-in examples")
    args = parser.parse_args()
    torch.set_num_threads(1)
    summary = []
    for order, named in itertools.product(itertools.permutations(NAMES), [True, False]):
        trace, changed = run(order, named)
        proc = subprocess.run([ROOT / ".lake/build/bin/resume", "check", "-"], text=True,
                              input=json.dumps(trace), capture_output=True, timeout=30)
        require(proc.returncode == int(bool(changed)), (order, named, proc))
        summary.append(dict(order=order, restore="dcp" if named else "positional",
                            changed_next_weights=changed, check=json.loads(proc.stdout)))
        if order == ("right", "left", "skip"):
            verify("adam.json" if named else "positional.json", trace, args.write)
    verify("differential.json", dict(torch=torch.__version__, cases=summary), args.write)
    print("CPU AdamW: 6 permutations × 2 loaders, 7 equal continuations and 5 divergent")
    print("All 12 pairs of local AdamW updates reassembled to the dense restored step")


def verify(name, doc, write):
    text = json.dumps(doc, indent=2) + "\n"
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text(text)
    else:
        require((OUT / name).read_bytes() == text.encode("utf-8"), name)


if __name__ == "__main__":
    main()
