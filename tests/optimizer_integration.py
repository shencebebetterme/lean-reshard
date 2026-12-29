"""Adversarial tests on live PyTorch 2.10 optimizer tensors, including ties."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import optimizer_capture as capture


class TestOrigins(unittest.TestCase):
    def setUp(self):
        self.model = capture.Tiny()
        self.opt = capture.optimizer(self.model, capture.NAMES)
        for i in range(3):
            capture.step(self.model, self.opt, i)

    def test_equal_values_swapped_in_named_load(self):
        # Copy bits without sharing tensors. This makes all conventional
        # payload comparisons insensitive to the transposition below.
        for slot, tensor in self.opt.state[self.model.left].items():
            self.opt.state[self.model.right][slot].copy_(tensor)
        before = capture.snapshot(self.model, self.opt)
        data, owners = capture.loader_input(self.model, self.opt, named=True)
        states = data["state"]
        states["left"], states["right"] = states["right"], states["left"]
        live = capture.Tiny()
        live.load_state_dict(self.model.state_dict())
        restored = capture.optimizer(live, capture.NAMES)
        capture.set_optimizer_state_dict(live, restored, data)
        origins = capture.observed_origins(live, restored, owners)
        self.assertEqual(origins["left"], "right")
        self.assertEqual(origins["right"], "left")
        after = capture.snapshot(live, restored)
        self.assertEqual(before, after)
        workers = [capture.LocalOptimizer(live, restored, rank) for rank in range(2)]
        trace = capture.project(before, after, origins, workers)
        p = subprocess.run([ROOT / ".lake/build/bin/resume", "check", "-"],
                           input=json.dumps(trace), text=True, capture_output=True, timeout=30)
        self.assertEqual(p.returncode, 1, p)
        self.assertIn("left: optimizer state came from right", json.loads(p.stdout)["detail"])
        # Correct provenance is stronger than equal continuation in this case.
        capture.step(self.model, self.opt, 3)
        capture.step(live, restored, 3)
        self.assertEqual(capture.snapshot(self.model, self.opt), capture.snapshot(live, restored))

    def test_mixed_state(self):
        data, owners = capture.loader_input(self.model, self.opt, named=False)
        left, right = data["state"][0], data["state"][1]
        left["step"], right["step"] = right["step"], left["step"]
        self.opt.load_state_dict(data)
        with self.assertRaisesRegex(ValueError, "mixed state origins"):
            capture.observed_origins(self.model, self.opt, owners)

    def test_unobserved_tensor(self):
        data, owners = capture.loader_input(self.model, self.opt, named=False)
        data["state"][0]["exp_avg"] = data["state"][0]["exp_avg"].clone()
        self.opt.load_state_dict(data)
        with self.assertRaisesRegex(ValueError, "unobserved tensor"):
            capture.observed_origins(self.model, self.opt, owners)

    def test_wrong_gradient_slice(self):
        workers = [capture.LocalOptimizer(self.model, self.opt, rank) for rank in range(2)]
        capture.local_shards(capture.snapshot(self.model, self.opt), workers)
        capture.step(self.model, self.opt, 3)
        workers[0].offsets["left"] -= 1
        for worker in workers:
            worker.step(self.model)
        with self.assertRaisesRegex(ValueError, "local payload mismatch"):
            capture.local_shards(capture.snapshot(self.model, self.opt), workers)

    def test_missing_group(self):
        self.opt.param_groups.pop()
        with self.assertRaisesRegex(ValueError, "exactly once"):
            capture.snapshot(self.model, self.opt)

    def test_missing_state(self):
        self.opt.state.clear()
        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            capture.snapshot(self.model, self.opt)

    def test_aliased_tensor(self):
        self.opt.state[self.model.right]["step"] = self.opt.state[self.model.left]["step"]
        with self.assertRaisesRegex(ValueError, "shared storage"):
            capture.snapshot(self.model, self.opt)

    def test_wrong_step_dtype(self):
        state = self.opt.state[self.model.left]
        state["step"] = state["step"].double()
        with self.assertRaisesRegex(ValueError, "expected CPU float32"):
            capture.snapshot(self.model, self.opt)

    def test_corrupted_dcp_export(self):
        for field in ("name", "group", "moment", "flag"):
            with self.subTest(field=field):
                export = capture.get_optimizer_state_dict(self.model, self.opt)
                if field == "name":
                    del export["state"]["bias"]
                elif field == "group":
                    export["param_groups"][0]["params"].reverse()
                elif field == "moment":
                    export["state"]["right"] = dict(export["state"]["left"])
                else:
                    export["param_groups"][0]["foreach"] = None
                with patch.object(capture, "get_optimizer_state_dict", return_value=export):
                    with self.assertRaises(ValueError):
                        capture.snapshot(self.model, self.opt)


if __name__ == "__main__":
    capture.torch.set_num_threads(1)
    unittest.main()
