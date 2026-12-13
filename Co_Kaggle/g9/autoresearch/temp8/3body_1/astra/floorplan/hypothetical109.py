"""Exact check: one new n109 room prototype does not open the n499 gate."""
import json
from fractions import Fraction
from pathlib import Path

Q = 10**6
W = 22_820_000
waste_budget = W * W - 499 * Q**2
prototypes = json.loads(Path(__file__).with_name("catalogue.json").read_text())
multipliers = [22335224081, 19563278820, 0, 3855812710, 4111236231]
capacities = [484, 25281, 484, 484, 25281]

def charges(room):
    w, h, count = (room[key] for key in ("w", "h", "k"))
    waste = w * h - count * Q**2
    assert waste >= 0
    out = []
    for mode, scale in (("unit", 1), ("unit", 7), ("boost", 1),
                        ("budget", 1), ("budget", 7)):
        cap = W * scale // Q
        gap = (cap + 1) * Q - W * scale
        def size(x):
            if mode == "unit":
                return (cap - scale * (W - x) // Q if 2*x > W else scale*x//Q)
            if mode == "boost":
                return (10 * scale * x + gap - 1) // (10 * Q)
            return (scale * x * waste_budget + (gap - 1) * waste) // (Q * waste_budget)
        out.append(size(w) * size(h))
    return out

exact_upper = Fraction(sum(multipliers), 10**8)
assert len(prototypes) == 1759 and all(y >= 0 for y in multipliers)
assert exact_upper < 499
for height in (10_949_000, 10_916_189):
    new = {"w": 10_913_000, "h": height, "k": 109}
    for room in [*prototypes, new]:
        lhs = sum(Fraction(y*a, 10**8*b) for y,a,b in
                  zip(multipliers, charges(room), capacities))
        assert lhs >= room["k"], room
    print(json.dumps({"new_microunit_dims": [new["w"], new["h"]],
                      "same_axes_charge": charges(new), "rows": 1760,
                      "conditional_upper": str(exact_upper),
                      "decimal_upper": float(exact_upper), "positive_residual": 0}))
