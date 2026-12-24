"""Offline smoke through the shipped PolicyAgent; no RPC, Kaggle score, or simulator rollout."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

import numpy as np
from gymnasium import spaces
from test_build import REPO, V68, example_metadata


def probe(notebook: Path, repo: Path):
    # The shipped transport imports gRPC and binds a server. Replace *only* its two
    # adapters. The policy base, per-building reset and route to get_action are the
    # actual competition code from smart_buildings_inference_server.py.
    received = []

    class LocalGymServer:
        def __init__(self, make_agent):
            self.agent = make_agent()

        def run(self):
            received.append(self.agent)

    mods = {}
    for key, name, implementation in (
        ("remote_game_drivers.gymnasium_remote_driver.remote_agent", "RemoteAgent", object),
        ("remote_game_drivers.hearth_integrations.gymnasium.gym_inference_server", "GymInferenceServer", LocalGymServer),
    ):
        mods[key] = types.ModuleType(key)
        setattr(mods[key], name, implementation)
    base = repo / "Co_Kaggle/g8/competition_material/Data/kaggle_evaluation"
    spec = importlib.util.spec_from_file_location("_v70_shipped_protocol", base / "smart_buildings_inference_server.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("shipped inference server file missing")
    shipped = importlib.util.module_from_spec(spec)
    package = types.ModuleType("kaggle_evaluation")
    package.smart_buildings_inference_server = shipped
    policy = types.ModuleType("_v70_notebook_under_test")
    mods.update({spec.name: shipped, package.__name__: package, policy.__name__: policy})
    with patch.dict(sys.modules, mods):
        spec.loader.exec_module(shipped)
        for cell in json.loads(notebook.read_bytes())["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), notebook.name, "exec"), policy.__dict__)
        assert len(received) == 1 and isinstance(received[0], shipped.PolicyAgent)
        agent = received[0]
        meta = example_metadata()
        action_space = spaces.Dict({
            "continuous_action": spaces.Box(-1, 1, shape=(meta["n_continuous_action"],), dtype=np.float32),
            "discrete_action": spaces.Box(0, 1, shape=(meta["n_discrete_action"],), dtype=np.int32),
        })
        def scenario():
            acts = []
            for t in range(12):
                h, d = 2*np.pi*(10+t/12)/24, 4*np.pi/7
                obs = np.array([np.cos(h), np.sin(h), np.cos(d), np.sin(d),
                                270., 350., 295., 1., 1., 1.], dtype=np.float32)
                info = {shipped.BUILDING_META_DATA: meta} if t == 0 else {}
                action = agent.choose_action(action_space, obs, info)
                if not action_space.contains(action):
                    raise AssertionError(f"invalid action at tick {t}")
                acts.append({k: v.copy() for k,v in action.items()})
            return acts, agent._policy
        first, a = scenario(); second, b = scenario()
        if a is b:
            raise AssertionError("policy state was reused across scenario boundaries")
        for u,v in zip(first, second):
            for k, x in u.items():
                np.testing.assert_array_equal(x, v[k])
                if x.dtype != action_space[k].dtype:
                    raise AssertionError(f"wrong {k} dtype: {x.dtype}")
        return {"source": notebook.name, "scenarios": 2, "actions_checked": 24,
                "fresh_state": True, "official_adapter": "PolicyAgent.choose_action", "rpc": False}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=REPO)
    p.add_argument("--notebook", type=Path)
    args = p.parse_args()
    default = args.repo / "Co_Kaggle/g8/submissions" / V68.name
    print(json.dumps(probe(args.notebook or default, args.repo), indent=2))
