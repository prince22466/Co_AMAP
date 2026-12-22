"""Reproduce the local V67/V68/V69 comparisons with the stock simulator."""
import argparse
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch

import numpy as np

from Co_Kaggle.g8.rl.common.simulator import default_data_root
from Co_Kaggle.g8.submissions.compare_v67 import (
    EmergencyAudit, HOLIDAYS, LAYOUTS, WEEKNIGHTS, WEEKENDS, rollout,
)
from .export import notebook_path

CASES = {**WEEKENDS, **WEEKNIGHTS, **HOLIDAYS, **LAYOUTS}
DEFAULT_CASES = ("fairbanks_feb", "fairbanks_tue", "thanksgiving",
                 "thanksgiving_prior_workday", "phoenix_sun")
STRESS = "shifted_late_arrival"
CASES[STRESS] = ("building_train_8/fairbanks_8", "2023-02-07 04:00", 40)


class PairedAudit(EmergencyAudit):
    def __init__(self):
        super().__init__()
        self.actions = []
        self.occupancy = sha256()
        self.holiday_ticks = self.recovery_raises = self.boiler_swaps = 0

    def attach(self, policy, env):
        super().attach(policy, env)
        get_action = policy.get_action

        def capture(obs):
            before_recovery = getattr(policy.actor, "v68_target_raises", 0)
            before_boiler = policy.actor.decisions.get("v69_joint_rerank", 0)
            action = get_action(obs)
            self.recovery_raises += max(0, getattr(policy.actor, "v68_target_raises", 0) - before_recovery)
            self.boiler_swaps += max(0, policy.actor.decisions.get("v69_joint_rerank", 0) - before_boiler)
            parts = (action["continuous_action"], action["discrete_action"])
            self.actions.append(sha256(b"".join(x.tobytes() for x in parts)).digest())
            self.holiday_ticks += bool(policy.actor.holiday_mode)
            return action

        policy.get_action = capture

    def record_rooms(self, info, comfort):
        self.occupancy.update(info.start_timestamp.SerializeToString())
        self.occupancy.update(info.end_timestamp.SerializeToString())
        for zone, room in sorted(info.zone_reward_infos.items()):
            self.occupancy.update(zone.encode() + b"\0")
            self.occupancy.update(struct.pack("!d", room.average_occupancy))
        super().record_rooms(info, comfort)


def run(job):
    version, case = job
    audit = PairedAudit()
    scenario, start, hours = CASES[case]
    path = notebook_path(version)
    notebook_hash = sha256(path.read_bytes()).hexdigest()
    data_root = default_data_root()
    if str(data_root) not in sys.path:
        sys.path.insert(0, str(data_root))
    config = data_root / "smart_buildings" / "training_scenarios" / scenario / "config.gin"
    scope = nullcontext()
    if case == STRESS:
        # Keep HVAC opening and other Gin settings unchanged. The stock
        # rollout separately patches the configured scenario start time.
        original = Path.read_text
        tag = "earliest_expected_arrival_hour = 6\n"
        if original(config, encoding="utf-8").count(tag) != 1:
            raise RuntimeError("The late-arrival fixture no longer matches its input")

        def shifted(path, *args, **kwargs):
            source = original(path, *args, **kwargs)
            return source.replace(tag, "earliest_expected_arrival_hour = 8\n", 1) if path == config else source

        scope = patch.object(Path, "read_text", shifted)
    with scope:
        loss, headcount = rollout(version, scenario, start, hours, audit=audit)
    if notebook_hash != sha256(path.read_bytes()).hexdigest():
        raise RuntimeError(f"V{version} changed during evaluation")
    if len(loss) != hours * 12 or audit.steps != len(loss) or len(audit.actions) != len(loss):
        raise RuntimeError(f"Incomplete trace: {job}")
    np.testing.assert_allclose(audit.loss, loss.sum(), rtol=1e-6, atol=1e-8)
    stats = {
        "steps": len(loss), "loss": float(loss.mean()),
        "discomfort": audit.comfort / len(loss), "energy_cost": audit.energy / len(loss),
        "carbon": audit.carbon / len(loss), "occupied_room_steps": audit.occupied,
        "cold_room_steps": audit.occupied_cold, "hot_room_steps": audit.occupied_hot,
        "emergency_calls": audit.calls, "holiday_ticks": audit.holiday_ticks,
        "early_room_target_raises": audit.recovery_raises, "boiler_first_action_swaps": audit.boiler_swaps,
        "scenario": scenario, "start_override": start, "notebook_sha256": notebook_hash,
        "config_sha256": sha256(config.read_bytes()).hexdigest(),
        "occupancy_sha256": audit.occupancy.hexdigest(),
        "headcount_sha256": sha256(np.asarray(headcount, dtype="<f8").tobytes()).hexdigest(),
        "action_sha256": sha256(b"".join(audit.actions)).hexdigest(),
    }
    if case == STRESS:
        stats["occupancy_earliest_arrival_override"] = "06:00 to 08:00 local"
    return job, stats, audit.actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append",
                           choices=tuple(case for case in CASES if case != STRESS))
    selection.add_argument("--late-arrival-stress", action="store_true",
                           help="Compare V67/V68 with an intentional 2h occupancy delay")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = (STRESS,) if args.late_arrival_stress else (args.case or DEFAULT_CASES)
    versions = (67, 68) if args.late_arrival_stress else (67, 68, 69)
    if len(set(cases)) != len(cases):
        parser.error("Duplicate cases")
    jobs = [(v, case) for case in cases for v in versions]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = {job: (stats, actions) for job, stats, actions in pool.map(run, jobs)}
    receipt = {}
    for case in cases:
        base, base_actions = results[(67, case)]
        receipt[case] = {}
        for v in versions:
            stats, actions = results[(v, case)]
            for key in ("steps", "headcount_sha256", "occupancy_sha256", "config_sha256"):
                if stats[key] != base[key]:
                    raise RuntimeError(f"Unpaired {key}: {case}, V{v}")
            changed = [i for i, (a, b) in enumerate(zip(base_actions, actions, strict=True))
                       if a != b]
            stats["changed_action_steps"] = len(changed)
            stats["first_changed_action_index_zero_based"] = changed[0] if changed else None
            receipt[case][f"v{v}"] = stats
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
