"""Policy boundary, training evidence, frozen score and notebook regressions."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from ..common.evaluation import mean_loss, split_scenarios
from ..common.simulator import default_data_root, discover_scenarios, load_controller
from ..p5.train import read_json
from ..p6.checkpoint import G8
from .checkpoint import P6, load_p7
from .dispatch import WeatherActor
from .evaluate import paired_report
from .export import export
from .model import ZoneActor
from .train import (
    HEATING_CASES,
    SELECTION,
    SIGMA,
    START,
    TRAIN,
    base_parameters,
    policy,
)

RUN = Path(__file__).parent / "results"


def two_zones():
    zones = [{"temp": 2, "damper": 3, "valve": 4}, {"temp": 3, "damper": 5, "valve": 6}]
    return SimpleNamespace(
        fields={"comfort_mode_now": 0, "comfort_mode_soon": 1},
        comfort=(294.0, 297.0),
        ahus=[{"zones": zones, "pressure": 0, "supply": 1, "run": 0}],
        water_run=1,
        water_supply=7,
        water_pressure=8,
        _make_idle_actions=lambda: (
            np.full(9, -1.0, dtype=np.float32),
            np.zeros(2, dtype=np.int32),
        ),
        _value=lambda obs, idx: float(obs[idx]),
        _read_zone=lambda obs, z, band: (
            {"temperature_k": obs[z["temp"]], "heating_error_k": max(0, band[0] - obs[z["temp"]])}
            if np.isfinite(obs[z["temp"]])
            else None
        ),
    )


class P7Tests(unittest.TestCase):
    def test_idle_mixed_demand_and_fallback(self):
        actor, base = ZoneActor(), two_zones()
        idle = actor.zone_action(base, [0, 0, 287, 310])
        self.assertFalse(idle["discrete_action"].any())
        mixed = actor.zone_action(base, [0, 1, 287, 310])
        np.testing.assert_array_equal(mixed["discrete_action"], [1, 1])
        commands = mixed["continuous_action"]
        self.assertEqual(commands.dtype, np.float32)
        self.assertTrue(np.all(np.abs(commands) <= 1))
        self.assertEqual(commands[4], 1)
        self.assertEqual(commands[6], -1)
        self.assertGreater(commands[0], -0.8)
        self.assertIs(actor.apply(base, [1, 0, np.nan, 310], idle), idle)

    def test_raw_and_standardized_outdoor_temperatures_choose_same_controller(self):
        base = two_zones()
        base.ahus[0]["outdoor"] = 4
        base._outdoor_temperature = lambda obs, i: 295 + 10 * obs[i]
        parent = Mock()
        actor = WeatherActor(parent, ZoneActor(), 275, 290, 0.22)
        for reading in (263.0, -3.2):
            action = actor.apply(base, [1, 0, 289.0, 289.0, reading], {})
            self.assertEqual(action["discrete_action"][1], 1)
        parent.apply.assert_not_called()
        for reading in (285.0, -1.0, float("nan")):
            self.assertIs(
                actor.apply(base, [1, 0, 289.0, 289.0, reading], {}), parent.apply.return_value
            )

    def test_warm_override_requires_cooling_only(self):
        base = two_zones()
        base.ahus[0]["outdoor"] = 4
        base._schedule_fallback = lambda obs: base.comfort
        continuous, discrete = base._make_idle_actions()
        original = {"continuous_action": continuous, "discrete_action": discrete}
        parent = Mock()
        parent.apply.return_value = original
        actor = WeatherActor(parent, ZoneActor(), 275, 290, 0.22)
        cooling = actor.apply(base, [1, 0, 300, 305, 290], original)
        self.assertEqual(cooling["discrete_action"][0], 1)
        self.assertGreater(cooling["continuous_action"][3], 0)
        self.assertEqual(cooling["continuous_action"][5], 1)
        self.assertTrue(np.all(continuous == -1))
        self.assertFalse(discrete.any())
        for temp in (289, np.nan):
            mixed = actor.apply(base, [1, 0, temp, 305, 290], original)
            for key, values in original.items():
                np.testing.assert_array_equal(mixed[key], values)

    def test_incomplete_zone_checkpoint_is_rejected(self):
        best = read_json(RUN / "best.json")
        for key in best["zone"]:
            with self.subTest(key=key):
                zone = best["zone"].copy()
                del zone[key]
                with self.assertRaisesRegex(ValueError, "every zone policy coefficient"):
                    load_p7({**best, "zone": zone})

    def test_export_matches_release(self):
        with TemporaryDirectory() as tmp:
            nb = Path(tmp) / "p7.ipynb"
            export(RUN / "best.json", nb)
            self.assertEqual(
                read_json(nb), read_json(G8 / "submissions/submission-nb - Version 37.ipynb")
            )
            load_controller(23, path=nb)

    def test_recorded_training_reconstructs_checkpoint(self):
        cases = split_scenarios(discover_scenarios(default_data_root()))
        history = read_json(RUN / "training.json")
        best = read_json(RUN / "best.json")
        center = np.log(START)
        for update in history["updates"]:
            for rows in update["rows"]:
                self.assertEqual([r["scenario"] for r in rows], TRAIN)
            losses = np.array([[r["mean_loss"] for r in rows] for rows in update["rows"]])
            plus, minus = losses[::2], losses[1::2]
            slopes = ((plus - minus) / np.maximum(0.01, (plus + minus) / 2)).mean(axis=1) / (
                2 * SIGMA
            )
            np.testing.assert_allclose(slopes, update["slopes"])
            center -= 0.40 * slopes / max(0.5, np.linalg.norm(slopes))
            np.testing.assert_allclose(
                list(base_parameters(policy(center)).values()), list(update["proposal"].values())
            )
        self.assertTrue(set(TRAIN + SELECTION + HEATING_CASES) <= set(cases["train"]))
        self.assertFalse(set(TRAIN) & set(SELECTION))
        for filename, candidates, expected, scenario_ids in (
            ("training.json", "finalists", base_parameters(ZoneActor(**best["zone"])), SELECTION),
            ("heating.json", "candidates", best["zone"], HEATING_CASES),
            ("weather.json", "candidates", best["weather"], SELECTION),
        ):
            screen = read_json(RUN / filename)
            for rows in screen["rows"]:
                self.assertEqual([r["scenario"] for r in rows], scenario_ids)
            winner = min(range(len(screen["rows"])), key=lambda i: mean_loss(screen["rows"][i]))
            self.assertEqual(screen[candidates][winner], expected)
        self.assertNotEqual(base_parameters(load_p7(best).cold), base_parameters(ZoneActor()))

    def test_paired_benchmarks(self):
        cases = split_scenarios(discover_scenarios(default_data_root()))
        cases["unused_train"] = sorted(set(cases["train"]) - set(TRAIN + SELECTION + HEATING_CASES))
        best = read_json(RUN / "best.json")
        for split, horizon in (
            ("validation", 864),
            ("test", 864),
            ("test", "full"),
            ("unused_train", 864),
        ):
            report = read_json(RUN / f"{split}_{horizon}.json")
            self.assertEqual(report, paired_report(report["baseline"], report["rl"], best))
            self.assertEqual([r["scenario"] for r in report["rl"]], cases[split])
            if split != "unused_train":
                parent = read_json(P6.parent / f"{split}_{horizon}.json")
                self.assertEqual(parent["checkpoint"], best["p6"])
                self.assertEqual(parent["seed"], report["seed"])
                self.assertEqual(parent["rl"], report["baseline"])
                self.assertTrue(report["exceeds_15_percent"])
            for row in report["baseline"] + report["rl"]:
                full = horizon == "full"
                self.assertEqual(row["steps"], 8641 if full else horizon)
                self.assertEqual(row["full_episode"], full)
                self.assertEqual(row["terminated"], full)
                self.assertFalse(row["truncated"])
                self.assertAlmostEqual(
                    sum(row["loss_components"].values()), row["mean_loss"], places=8
                )
