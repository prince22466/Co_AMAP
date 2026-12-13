# n104→105: a moving mixed-bearing conversion front cannot replace this 45-tile bank with 46

**Result: the mixed front can supply at most 40 units at side 10.710.** The intact 45 are already legal. Every tested delayed-conversion front, at every continuous translation in the declared strip, is at least six units short of the needed 46. The pure upright and pure inclined controls have proven upper bounds 45 and 36 in their respective declared families. No n105 produced, no score offer. This is not a bound for unrestricted replacements for the 45, a different bank, other bearings, an arbitrary origin, or moving the 59 retained tiles.

### Why test this material?

A previous independent, exact rational control in `research_astra_solver/quadmodule` packed **49 mixed tiles** into a nonrectangular chamber that can hold at most 47 upright or 48 inclined at its two constituent bearings, allowing arbitrary centers in either common-bearing control. We replayed its rational vertex/chord certificate and all distinct three-parser witnesses, without reusing terminal control poses in the new candidate. The original source n104 fits at 10.707106781186556. A true n105 at 10.710 would save about .00774 directly against its 10.78930378… reference, without any integer-frame assumption. Area alone was insufficient: W²−59=55.7041, and 46 units require 82.58% of that theoretical open area, but it does not all lie in usable slots.

Only original S13 IDs 0–44 were released: 45 strictly upright tiles in a 9-level northwest staircase. The actual original vertices and poses of IDs 45–103 were never moved, scaled or refit. Both original 104 and fixed 59 are admitted on raw/round-trip/default at 10.707106781186556; the smallest mathematically enclosed source pair margin is >4.99×10⁻¹⁶ and the centered target-wall clearance is >.0014466094. The loader consumes the n104 group then stops; only the integrity SHA reads whole S13 bytes. No n105 targets, outside coordinates, final optimizer, additional widths or Kaggle action.

### How the variable front preserves real geometry

Use local axes (+world x, −world y) into the box from the northwest corner. Let e=(12/13,5/13)=(c,s), f=(−s,c), g=1/13, V=29/26 and h=17/26. Each column j chooses kⱼ=j+1+dⱼ, where dⱼ∈{0,1,2} and kⱼ must be nondecreasing. These switches are a discrete shape variable, not determined by the translation.

* At integer row i<kⱼ, put an e-oriented unit square centered at (h,h)+j e+i(g,V).
* Otherwise put an upright unit at x=j+½, y=i+j/2+dⱼ/12+131/156.
* Multiply the **centers only** by 1.00000001 for reliable serialization, then add a single common translation with x∈[−½,½], y∈[−8,8]. These fixed choices, one released bank and one orientation were registered before the search. Include every site that fits both the box and the true occupied union of the 59. No quadrilateral, bank envelope or predetermined vacancy was removed.

For inclined rows f·(g,V)=1; units in the same row separate on e, different rows on f. Uprights in distinct columns separate on x and within a column on y. The first upright's lower support on f is exactly the top support of the last inclined row kⱼ−1. For a later inclined tile in column j'>j, its left support is j'c+i'g≥(j+1)c+kⱼg≥j+1. A column j'≤j has already converted by row kⱼ because the switches are monotone. These exhaust all cross-bearing cases, including staggered fronts. Dilation increases separations, and clipping entire units cannot introduce new collisions.

No physically eligible exterior index was truncated. After removing the translation and dilation, the local coordinate bounds for an in-box center imply |x−h|≤13 and |y−h|≤20. For inclined sites the lattice determinant is 1, so |j|≤13V+20g<17 and |i|≤13s+20c<24. For upright sites |j|≤12 by x and |i|<27 by the formula for y. The complete code window [−32,32]² includes each. Pure controls use a regular upright grid and the same inclined (e,(g,V)) array, respectively; no alternative material is added to them.

### Continuous budget; exact distinction between witnesses and upper bounds

| Family | Actual best of the limited sampled physical witnesses | Continuous upper on incoming units | Merged literal count |
|---|---:|---:|---:|
| Variable mixed front | 35 | **40** | 94 |
| Pure regular upright control | 36 | **45** | 95 |
| Pure inclined control | 33 | **36** | 92 |
| Actual unchanged original bank (control, not a sampled front) | **45** | not needed | **104** |

The three generated merged CSVs each pass all three official-v20 parser routes plus independently enclosed separating-axis and wall checks. They all span at least the fixed 59's 10.7071, so even the elementary side-10 grid beats each at its own count. The lower sampled counts are **not exact family optima**. In particular 36 is not the incumbent upright bank strength: the intact material already supplies 45. There is no 49-tile transfer result here.

`search.py` starts with 16 one-by-one closed origin slabs and retains a site as a possible survivor unless a wall obstruction or an actual strict tile overlap holds for the entire slab. Normal coefficients rounded to 1/Q, source and incoming centers rounded to 1/G have certified errors <1/Q, <1/G (Q=10⁶, G=2²²). An outer bound of 64G+8Q in QG dot units covers normal and center uncertainty. Collision proves strict overlap on all four actual normals at every origin in the slab; uncertain or tangent sites remain possible. Wall feasible intervals round outward. For each column and delay count every surviving site, an optimistic count because sites may require different translations in one slab. A three-state dynamic program enforces neighboring k order: previous delay d' may precede d exactly when d'≤d+1. The adaptive generator stopped at upper ≤45 across all closed terminal cells (mixed/upright/inclined: 92/140/80 node tests); zero unresolved, not a grid sampling statement.

`audit.py` recomputes the pure and simplified mixed site coordinates independently. Over **1,024 uniform closed origin squares of side 1/8** it uses a physically common inner square, centered at each cell midpoint. A translated unit at bearing (c,s) in a cell with half-side r always contains the centered proxy of half-side ½−r(|c|+|s|). If that proxy crosses a wall or strictly intersects a retained body, no origin in the cell can rescue the unit. It checks all four physical supports with independently enclosed fixed-point coefficients (Q=10⁷, G=2²⁴), then counts the most favorable admissible delay word by a reverse recurrence. Even this optimistic upper peaks at 40 for mixed (only two cells reach that bound), 45 upright, 36 inclined. Closed cells cover all shared boundaries and extremes. The audit also verifies every saved incoming site against its row index, recorded origin, monotonic word, true bounds and all three parsers, and checks original pose bytes for all 59 retained units.

### Replay

From this directory:
```sh
sh check.sh ../../../s13.csv ../../../local_replay ../../../research_astra_solver/quadmodule
```
The command rechecks the inherited control (in a temp directory), all original and generated witnesses, regenerates the adaptive bounds and independently checks the uniform proof. No network, Kaggle or paid compute. Requires Python, NumPy, pandas, mpmath and the pinned local metric plus its existing project helpers for the inherited control.

