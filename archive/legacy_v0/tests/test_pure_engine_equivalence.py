"""Numerical regressions. Never use archived output paths as write targets."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from solvers.mccfr_trajectory import GPU_MEMORY_CEILING_BYTES

from core.scenario_spec import ScenarioSpec
from core.trajectory_engine import TrajectoryEngine
from experiments import n8_crosscheck, run_megumi_n8_t8 as run
from scenarios.megumi_n8_t8 import SCENARIO


class Equivalence(unittest.TestCase):
    def test_full_support(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(n8_crosscheck, "OUT", Path(tmp)):
            torch.manual_seed(20261215)
            data = n8_crosscheck.run_crosscheck(device="cuda" if torch.cuda.is_available() else "cpu", iterations=200, verbose=False)
            self.assertEqual(tuple(data[k] for k in "NTK"), (3, 3, 3))
            for k in ("max_policy_abs_error", "max_utility_abs_error"):
                self.assertEqual(data[k], 0.0)

    def test_spec(self):
        self.assertIsInstance(SCENARIO, ScenarioSpec)
        mats = run.dirichlet_batch(run.base_matrices({}), 1, 20261215)
        env = TrajectoryEngine(SCENARIO, mats, dict(run.CALIBRATED, d_motive=0),
                               device="cpu", L=32)
        ev = env.simulate(env.legal.double())
        self.assertEqual(ev["utilities"].shape, (32, 8, 4))
        self.assertFalse(ev["scores"][:, 4:].any())
        self.assertTrue(torch.equal(ev["actions"], env.simulate(env.legal.double())["actions"]))

    @unittest.skipUnless(torch.cuda.is_available(), "archived anchor requires CUDA")
    def test_cuda_anchor(self):
        self.assertEqual(run.MASTER_SEED, 20261215)
        archive = Path(__file__).resolve().parents[1]/"results/megumi_n8_t8/baseline_diagnostics.json"
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "OUT", Path(tmp)):
            torch.manual_seed(20261215)
            torch.cuda.reset_peak_memory_stats()
            previous = torch.are_deterministic_algorithms_enabled()
            warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                _, policy, _ = run.anchor("cuda")
            finally:
                torch.use_deterministic_algorithms(previous, warn_only=warn_only)
            actual = (Path(tmp)/archive.name).read_bytes()
            observed, expected = json.loads(actual), json.loads(archive.read_bytes())
            # Allocation telemetry is process dependent. Compare the full
            # equilibrium record exactly and enforce a separate memory budget.
            peak = observed.pop("gpu_memory_peak_bytes")
            archived_peak = expected.pop("gpu_memory_peak_bytes")
            print(f"GPU allocated peak {peak} bytes, archived {archived_peak}")
            self.assertEqual(set(observed), set(expected))
            for name in expected:
                self.assertEqual(observed[name], expected[name], name)
            self.assertLessEqual(peak, GPU_MEMORY_CEILING_BYTES)
            self.assertEqual(len(run.verify_wiring("cuda", policy)), 14)
