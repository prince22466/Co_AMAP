"""Fang's strict k²−k+1 guarantee compared with the pinned S13 scalar frontier.

No geometry is loaded and a projected counterfactual is not a packing.
Primary construction summary: https://evand.github.io/square-packing/k2c/packings.html
"""
import argparse
import json
from pathlib import Path
from autoresearch.common.score_official import file_hash, load_sides
from autoresearch.temp8.dotty_1.incumbent_pareto.rank import formulas,projection,SIDES

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sides", type=Path)
    opt = parser.parse_args()
    assert file_hash(opt.sides) == SIDES
    base = load_sides(opt.sides)
    state = formulas(base)
    rows = []
    for k in range(15,32):
        cap = max(i for i in range(1,1001) if base[i] and float(base[i]) < k - 1e-6)
        floor = k*k-k+1
        q = projection(cap+1,k-.02,state)
        rows.append(dict(k=k, owned_material_strict_count=cap, fang_floor=floor,
                         s13_above_floor=cap-floor,
                         unachieved_extra_count=cap+1, unachieved_side=k-.02,
                         conditional_nominal_saving=q["total"],
                         conditional_worst_grid_filtered_saving=q["safe_robust"],
                         conditional_destinations=[r[0] for r in q["offers_detail"]]))
    print(json.dumps(rows,indent=2))

if __name__ == "__main__":
    main()
