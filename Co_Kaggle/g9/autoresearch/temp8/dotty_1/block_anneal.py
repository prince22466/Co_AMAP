"""Probe coordinated folds in original 9x9-derived layouts for 75 squares."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dotty_1.vacancy_relax import check, control, optimize, repair_fixed_axis, residual

TARGET = 8.9620
SCHEDULE = (9.10, 9.04, 8.998, 8.98, TARGET)
ARMS = ("wave", "quadrants", "zipper", "matched_noise")

def start(arm, trial):
    rng = np.random.default_rng(12841+trial)
    xy = np.array([(x, y) for y in range(9) for x in range(9)], dtype=float)
    xy -= 4
    # Match the deleted sites across all arms. Alternate three seam topologies.
    holes = ((10, 20, 30, 50, 60, 70), (4, 22, 38, 42, 58, 76),
             (12, 14, 30, 50, 66, 68))[trial % 3]
    xy = np.delete(xy, holes, axis=0)
    x, y = xy.T
    sign = 1 if trial % 2 == 0 else -1
    amp = (0.13, 0.21, 0.29, 0.36)[trial % 4]
    if arm == "wave":
        w = np.pi/7
        u = np.sin(w*y)
        v = np.sin(w*x)
        off = np.column_stack((u, -v))*amp/w
        angle = -sign*amp*(np.cos(w*x)+np.cos(w*y))/2
    elif arm == "quadrants":
        cx = np.where(x < 0, -2.25, 2.25)
        cy = np.where(y < 0, -2.25, 2.25)
        angle = sign*amp*np.where((x < 0) == (y < 0), 1, -1)
        dx, dy = x-cx, y-cy
        cos, sin = np.cos(angle), np.sin(angle)
        off = np.column_stack(((cos-1)*dx-sin*dy, sin*dx+(cos-1)*dy))
        sign = 1
    elif arm == "zipper":
        # Alternating rotations localized on a staircase junction.
        d = x-y
        angle = sign*amp*np.exp(-np.abs(d)/2.0)*np.cos(np.pi*(x+y)/3.0)
        s = np.tanh(d)
        off = np.column_stack((s, s))*(amp*1.7)
    else:
        off = rng.normal(0, amp*.55, xy.shape)
        angle = rng.normal(0, amp*.72, len(xy))
    xy = xy*(SCHEDULE[0]-1)/8 + SCHEDULE[0]/2 + sign*off
    return np.column_stack((xy,angle)) + rng.normal(0,.006,(len(xy),3))

def run(baseline, count, steps):
    receipt = {"baseline_sha256":hashlib.sha256(baseline.read_bytes()).hexdigest(),
               "positive_control":control(baseline,np.random.default_rng(885)),
               "schedule":SCHEDULE, "steps_per_side":steps, "runs":[]}
    offers = []
    for arm in ARMS:
        for trial in range(count):
            p = start(arm,trial)
            row = {"arm":arm,"trial":trial,"stages":[]}
            for ix, side in enumerate(SCHEDULE):
                if ix:
                    p[:,:2] -= (SCHEDULE[ix-1]-side)/2
                p, nit, (loss, peak) = optimize(p,side,steps)
                _, lp_side = repair_fixed_axis(p)
                stage = {"side":side,"nit":nit,"squared_overlap":loss,
                         "peak_residual":peak,"lp_bbox":lp_side}
                if lp_side is not None and lp_side < 8.9999999:
                    q, _ = repair_fixed_axis(p)
                    rows, exact = check(q)
                    stage["pinned_v20_side"] = exact
                    if rows is not None and exact < 8.9999999:
                        offers.append({"side":exact,"rows":rows})
                row["stages"].append(stage)
            print(arm,trial,row["stages"][-1],flush=True)
            receipt["runs"].append(row)
    receipt["best_verified_offer"] = min(offers,key=lambda r:r["side"]) if offers else None
    return receipt

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--steps",type=int,default=900)
    args=parser.parse_args()
    args.receipt.write_text(json.dumps(run(args.baseline,args.trials,args.steps),indent=2)+"\n")

if __name__=="__main__":
    main()
