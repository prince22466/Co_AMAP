"""Select P9 coefficients using fresh training-only episodic returns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

from ..common.evaluation import mean_loss, save_json, split_scenarios
from ..common.simulator import default_data_root, discover_scenarios, verify_training_manifest
from ..p4.train import rollout
from ..p5.train import output_writer
from ..p8.evaluate import validate_rows
from .checkpoint import load_candidate, payload


def variants(actor):
    s = actor.settings
    edits = {
        "p8": {"cold_enabled": False, "warm_enabled": False},
        "default": {},
        "both": {"warm_enabled": True},
        "warm_only": {"cold_enabled": False, "warm_enabled": True},
        "reset": {"water_min_k": 330., "water_min_bar": 8.},
        "p8_flow_with_reset": {"heat_margin": .9, "heat_gain": .25, "setback": 3.,
                               "cold_cooling_margin": .9, "cold_cooling_gain": .285,
                               "water_min_k": 330., "water_min_bar": 8.},
        "moderate_flow": {"cold_capacity": .85},
        "high_flow": {"cold_capacity": 1.8},
        "equal_valves": {"valve_weighting": False},
        "low_setback": {"setback": 0.},
        "high_setback": {"setback": 4.},
        "strong_cooling": {"warm_enabled": True, "cooling_gain": .4, "cooling_margin": 1.25},
        "economizer_off": {"economizer": False},
        "efficient_cooling": {"warm_enabled": True, "cooling_gain": .2, "cooling_margin": .35},
        "more_valves": {"valve_floor": .5},
        "deep_setback": {"setback": 5.},
    }
    return [(name, replace(actor, settings=replace(s, **kw))) for name,kw in edits.items()]


def screen(pool, root, candidates, cases, seeds, steps, path):
    rows = []
    for name, actor in candidates:
        result = list(pool.map(rollout, [(root,c,steps,seeds[c],actor) for c in cases]))
        if [r["scenario"] for r in result] != cases or any(
            (r["steps"],r["terminated"],r["truncated"],r["full_episode"]) != (steps,False,False,False)
            for r in result):
            raise ValueError("Incomplete training rollouts")
        # Same component reconciliation as the full evaluation; training rows
        # omit source, so attach the known shipped source for validation.
        tagged = [dict(r, source="shipped") for r in result]
        anchor = [dict(r, source="shipped") for r in rows[0]["rows"]] if rows else tagged
        validate_rows(tagged, anchor)
        rows.append({"name": name, "loss": mean_loss(result), "rows": result,
                     "checkpoint": payload(actor.settings)})
        save_json(path, {"steps":steps, "seeds": {c:seeds[c] for c in cases}, "candidates": rows})
        print(name, rows[-1]["loss"], flush=True)
    return sorted(rows,key=lambda r:r["loss"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--screen-steps",type=int,default=1728)
    p.add_argument("--selection-steps",type=int,default=4320)
    p.add_argument("--finalists",type=int,default=3)
    p.add_argument("--candidates",nargs="+")
    args=p.parse_args()
    if not (1<=args.screen_steps<=args.selection_steps<=8640
            and args.workers>=1 and args.finalists>=1):
        p.error("Invalid horizons or workers/finalists")
    root=default_data_root()
    cases=discover_scenarios(root)
    verify_training_manifest(root,cases)
    seeds={c:42+i for i,c in enumerate(cases)}
    train=split_scenarios(cases)["train"]
    focus=[c for c in train if c.split("/")[1].startswith(("fairbanks_","phoenix_"))]
    candidates=variants(load_candidate())
    if args.candidates:
        requested=set(args.candidates)|{"p8"}
        if not requested<={name for name,_ in candidates}:
            p.error("Unknown candidate")
        candidates=[(n,a) for n,a in candidates if n in requested]
    args.out.mkdir(parents=True,exist_ok=True)
    with output_writer(args.out/"best.json"):
        if any((args.out/name).exists() for name in ("best.json", "screen.json", "selection.json")):
            p.error("Choose a new training directory")
        with ProcessPoolExecutor(args.workers,mp_context=get_context("spawn")) as pool:
            ranked=screen(pool,root,candidates,focus,seeds,args.screen_steps,args.out/"screen.json")
            finalists={r["name"] for r in ranked[:args.finalists]}|{"p8"}
            selected=[(n,a) for n,a in candidates if n in finalists]
            ranked=screen(pool,root,selected,train,seeds,args.selection_steps,args.out/"selection.json")
        winner=ranked[0]
        save_json(args.out/"best.json",{**winner["checkpoint"],"selection_name":winner["name"],
                                      "selection_loss":winner["loss"],"selection_steps":args.selection_steps})
        print("Selected on training only:",winner["name"])


if __name__=="__main__":
    main()
