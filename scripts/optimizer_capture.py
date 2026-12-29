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
    assert t.dtype == torch.float32 and t.device.type == "cpu"
    return [v & 0xffffffff for v in t.detach().flatten().view(torch.int32).tolist()]


def snapshot(model, opt):
    # DCP exports FQNs even when the underlying state_dict uses positional IDs.
    export = get_optimizer_state_dict(model, opt)
    rows = []
    for idx, g in enumerate(export["param_groups"]):
        assert g["decoupled_weight_decay"]
        assert not any(g[k] for k in ("amsgrad", "maximize", "foreach", "fused",
                                     "capturable", "differentiable"))
        options = dict(lr=word(g["lr"]), beta1=word(g["betas"][0]), beta2=word(g["betas"][1]),
                       eps=word(g["eps"]), decay=word(g["weight_decay"]))
        for name in g["params"]:
            tensor = model.get_parameter(name)
            state = export["state"][name]
            assert set(state) == {"exp_avg", "exp_avg_sq", "step"}
            assert tensor.shape == state["exp_avg"].shape == state["exp_avg_sq"].shape
            count = state["step"].item()
            assert count.is_integer()
            info = dict(name=name, shape=list(tensor.shape), group=idx, options=options, step=int(count))
            cells = [list(x) for x in zip(words(tensor), words(state["exp_avg"]),
                                          words(state["exp_avg_sq"]), strict=True)]
            rows.append(dict(info=info, cells=cells))
    return rows


def project(before, after, origins):
    # Intended layout and local observations are separate projections.
    saved, loaded = [], []
    for row in before:
        n = len(row["cells"])
        cut = (n + 1) // 2
        target = [dict(rank=1, offset=0, count=cut), dict(rank=0, offset=cut, count=n-cut)]
        saved.append(dict(**row, target=target))
    for row in after:
        name = row["info"]["name"]
        pieces = torch.tensor_split(torch.tensor(row["cells"], dtype=torch.int64), 2)
        shards = [dict(rank=1, offset=0, cells=pieces[0].tolist()),
                  dict(rank=0, offset=len(pieces[0]), cells=pieces[1].tolist())]
        loaded.append(dict(info=row["info"], origin=origins[name], shards=shards))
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
    origins = {k: k for k, _ in ref.named_parameters()}
    if named:
        set_optimizer_state_dict(model, restored, deepcopy(get_optimizer_state_dict(ref, opt)))
    else:
        restored.load_state_dict(deepcopy(opt.state_dict()))
        # load_state_dict zips saved group IDs to the live group order.
        origins.update(zip(order, NAMES, strict=True))
    after = snapshot(model, restored)
    trace = project(before, after, origins)
    step(ref, opt, 3)
    step(model, restored, 3)
    reference = {row["info"]["name"]: row for row in snapshot(ref, opt)}
    actual = {row["info"]["name"]: row for row in snapshot(model, restored)}
    changed = [k for k in reference if any(x[0] != y[0] for x, y in
               zip(reference[k]["cells"], actual[k]["cells"], strict=True))]
    expected = named or order == NAMES
    assert (actual == reference) == expected and bool(changed) != expected, (order, named, changed)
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
        assert proc.returncode == int(bool(changed)), (order, named, proc)
        summary.append(dict(order=order, restore="dcp" if named else "positional",
                            changed_next_weights=changed, check=json.loads(proc.stdout)))
        if order == ("right", "left", "skip"):
            verify("adam.json" if named else "positional.json", trace, args.write)
    verify("differential.json", dict(torch=torch.__version__, cases=summary), args.write)
    print("CPU AdamW: 6 permutations × 2 loaders, 7 equal continuations and 5 divergent")


def verify(name, doc, write):
    text = json.dumps(doc, indent=2) + "\n"
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text(text)
    else:
        assert (OUT / name).read_text() == text, name


if __name__ == "__main__":
    main()
