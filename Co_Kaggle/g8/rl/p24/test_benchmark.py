"""Checks for strict pairing, building-balanced scores and the 15% loss and component gate."""

from contextlib import nullcontext
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import benchmark
from .benchmark import COLD_STEPS, COMPONENTS, SCORE_STEPS, job_key, load_progress, scores, summarize


def row(model, scenario="building_a/cold", loss=1.0, occupancy=3, cold=True, *, parts=None):
    if parts is not None:
        loss = math.fsum(parts)
    else:
        parts = (loss / 3,) * 3
    return {
        "model": model, "scenario": scenario, "source": "transfer", "steps": 432,
        "seed": 1, "simulator_seeds": {"occupancy": occupancy, "convection": occupancy + 1},
        "full_episode": False, "terminated": False, "truncated": False, "mean_loss": loss,
        "loss_components": dict(zip(COMPONENTS, parts, strict=True)),
        "cold_start": {
            window: {"steps": COLD_STEPS if cold else 0, **dict.fromkeys(COMPONENTS, loss / 3)}
            for window in ("first_3h", "first_occupied_3h")
        },
        "prior": {"activated": True},
    }


class PairedBenchmarkTests(unittest.TestCase):
    def test_building_balance_not_weather_count(self):
        rows = [row("p20", "a/cold", 2), row("p20", "a/hot", 4), row("p20", "b/cold", 9)]
        self.assertEqual(scores(rows)["loss"], 6)
        self.assertEqual(scores(rows)["first_3h_normalized"]["complete_episodes"], 3)

    def test_loss_gate_inclusive_and_zero_baseline_not_a_pass(self):
        base = row("p20", parts=(0.2, 0.4, 0.4))
        candidate = row("p24", parts=(0.2, 0.35, 0.30))
        result = summarize([base, candidate], ("p20", "p24"))["p24"]
        self.assertAlmostEqual(result["reduction_vs_p20"], 0.15)
        self.assertTrue(result["target_pass"])
        self.assertTrue(all(result["target_checks_vs_p20"].values()))

        candidate = row("p24", parts=(0.2, 0.35, 0.30000001))
        result = summarize([base, candidate], ("p20", "p24"))["p24"]
        self.assertFalse(result["target_checks_vs_p20"]["loss_at_least_15_percent_lower"])
        self.assertFalse(result["target_pass"])

        result = summarize([row("p20", loss=0), row("p24", loss=0)], ("p20", "p24"))["p24"]
        self.assertIsNone(result["reduction_vs_p20"])
        self.assertFalse(result["target_pass"])

    def test_separate_components_prevent_aggregate_tradeoffs(self):
        base = row("p20", parts=(0.2, 0.4, 0.4))
        for parts, failed in (
            ((0.15, 0.4, 0.29), "energy_lower"),
            ((0.15, 0.29, 0.4), "carbon_lower"),
            ((0.21, 0.28, 0.28), "discomfort_no_higher"),
        ):
            with self.subTest(failed=failed):
                candidate = row("p24", parts=parts)
                result = summarize([base, candidate], ("p20", "p24"))["p24"]
                self.assertTrue(result["target_checks_vs_p20"]["loss_at_least_15_percent_lower"])
                self.assertFalse(result["target_checks_vs_p20"][failed])
                self.assertFalse(result["target_pass"])

    def test_p23_is_separate_from_p20_gate(self):
        rows = [row("p20", parts=(0.3, 0.4, 0.3)), row("p23", parts=(0.1, 0.3, 0.2)),
                row("p24", parts=(0.2, 0.35, 0.25))]
        result = summarize(rows, ("p20", "p23", "p24"))["p24"]
        self.assertTrue(result["target_pass"])
        self.assertGreater(result["loss_delta_vs_p23"], 0)
        self.assertGreater(result["component_delta_vs_p23"]["comfort"], 0)

    def test_duplicate_or_different_seed_is_not_paired(self):
        base = row("p20")
        cand = row("p24", occupancy=15)
        with self.assertRaisesRegex(ValueError, "paired"):
            summarize([base, cand], ("p20", "p24"))
        with self.assertRaisesRegex(ValueError, "paired"):
            summarize([base, deepcopy(base)], ("p20",))

    def test_absence_of_occupied_window_is_not_zero_loss(self):
        result = scores([row("p20", cold=False)])
        self.assertEqual(result["first_occupied_3h_normalized"], {"complete_episodes": 0})

    def validate_live_and_resume(self, trajectory, steps):
        case = {k: trajectory[k] for k in ("scenario", "source", "seed")}
        job = (None, case, None, steps, 3, "p20")
        key = job_key("p20", case["scenario"], 3)
        header = {"check_no_prior": False}
        with patch.object(benchmark, "simulator_seeds",
                          return_value=nullcontext({"occupancy": 3, "convection": 4})), \
                patch.object(benchmark, "load_p20"), \
                patch.object(benchmark, "rollout_residual", return_value=deepcopy(trajectory)):
            yield "live", lambda: benchmark.run(job)
        with TemporaryDirectory() as directory:
            progress = Path(directory) / "progress.json"
            progress.write_text(json.dumps({"protocol": header, "rows": [trajectory]}))
            yield "resume", lambda: load_progress(progress, header, {key: job})[key]

    def test_exact_cap_accepts_normal_termination_or_capped_prefix(self):
        for terminal in (True, False):
            trajectory = dict(row("p20"), steps=SCORE_STEPS, full_episode=terminal, terminated=terminal)
            for path, validate in self.validate_live_and_resume(trajectory, SCORE_STEPS):
                with self.subTest(path=path, terminal=terminal):
                    self.assertIs(validate()["terminated"], terminal)

    def test_early_termination_truncation_and_invalid_scores_remain_rejected(self):
        for trajectory, steps, error in (
            (dict(row("p20"), full_episode=True, terminated=True), 432, "episode status"),
            (dict(row("p20"), steps=431, terminated=True), 432, "episode status"),
            (dict(row("p20"), steps=SCORE_STEPS, full_episode=True), SCORE_STEPS, "episode status"),
            (dict(row("p20"), steps=SCORE_STEPS, truncated=True), SCORE_STEPS, "episode status"),
            (dict(row("p20"), steps=SCORE_STEPS, full_episode=True, terminated=True,
                  mean_loss=2.0), SCORE_STEPS, "unreconciled"),
        ):
            for path, validate in self.validate_live_and_resume(trajectory, steps):
                with self.subTest(path=path, status=trajectory), self.assertRaisesRegex(ValueError, error):
                    validate()

    def test_resume_reuses_matching_rows_but_rejects_stale_or_duplicate(self):
        base = row("p20")
        case = {k: base[k] for k in ("scenario", "source", "seed")}
        job = (None, case, None, base["steps"], 3, "p20")
        key = job_key("p20", case["scenario"], 3)
        header = {"inputs": "current", "check_no_prior": False}
        with TemporaryDirectory() as directory:
            progress = Path(directory) / "progress.json"
            progress.write_text(json.dumps({"protocol": header, "rows": [base]}))
            self.assertEqual(load_progress(progress, header, {key: job}), {key: base})
            with self.assertRaisesRegex(ValueError, "changed"):
                load_progress(progress, {**header, "inputs": "different"}, {key: job})
            progress.write_text(json.dumps({"protocol": header, "rows": [base, base]}))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_progress(progress, header, {key: job})

    def test_resume_requires_matching_convection_seed(self):
        base = row("p20")
        case = {k: base[k] for k in ("scenario", "source", "seed")}
        job = (None, case, None, base["steps"], 3, "p20")
        key = job_key("p20", case["scenario"], 3)
        header = {"check_no_prior": False}
        base["simulator_seeds"]["convection"] = 17
        with TemporaryDirectory() as directory:
            progress = Path(directory) / "progress.json"
            progress.write_text(json.dumps({"protocol": header, "rows": [base]}))
            with self.assertRaisesRegex(ValueError, "simulator seeds"):
                load_progress(progress, header, {key: job})


if __name__ == "__main__":
    unittest.main()

