# Three points prove the central defect cannot be repaired without moving the exterior

In a box of side **6.74**, two width-0.74 cross junctions each admit a full-size diamond. The crossed construction starts with 36 upright squares and those two diamonds; it is **not** a legal 38, because exactly one pair of uprights overlaps at the reverse crossing. After freeing the four central uprights, **no arrangement of four arbitrary-bearing unit squares anywhere in the entire box** can coexist with the other 32 upright squares and both fixed diamonds. The fixed-exterior maximum is exactly **37**, attained geometrically by leaving three original upright squares. This does not exclude other 38-square packings or changes to the anchors or diamonds.

![Two cross junctions and a three-marker upper bound](junction.svg)

### From an extra tile to an obstruction

Index six columns i and six rows j from 0. Start their upright tile at center (i+½+δ[i≥f_j], j+½+δ[j≥f_i]), with δ=37/50 and f=(2,2,2,4,4,4). Put 45° unit squares at (2+δ/2,2+δ/2) and (4+δ/2,4+δ/2). Each positive crossing clears a true diamond when δ≥1/√2. Here the two diagonally opposed uprights 14 and 21 overlap in a 0.74×0.74 square. No other pair of the 38 overlaps. The two positive diamonds are kept in every test. The candidate repair frees the central four uprights with IDs 14,15,20,21; the 34 other bodies never move.

The structural control is the same unaltered geometry: remove only one conflicter and 37 are feasible analytically. In the targeted four-mover fit, 48 bounded free-angle starts optimized a common size along with eight centers and four bearings. Best fitted common size **0.9142135624**, versus the required 1. This numerical result is *not* an upper bound and the sub-unit tiles do not count. The decisive result below has no local optimizer assumptions.

### Why there cannot be a fourth replacement

Mark (2.93,3.81), (3.37,3.37), (3.81,2.93). **Every** additional legal full-size square in the entire closed box contains at least one of these three points in its **strict interior**. Nonoverlapping squares cannot share such a point. Hence at most three additions; no fourth can be inserted by translating or rotating anywhere, including outside the original four locations.

The proof enumerates a partition of continuous pose space, not sampled poses. Any unit center lies in [½,6.24]² by its inscribed disk; square symmetry allows θ between −π/4 and π/4. The rational interval −5/12 ≤ t=tan(θ/2) ≤ 5/12 covers this even on the endpoints. Each binary subdivision splits one closed interval into two children covering its parent. There are exactly 3,282 leaves and **zero unresolved**:

* 326: every possible center's radius-½ disk intersects a fixed obstacle strictly.
* 1,104: a rational square contained in **all** poses in that cell strictly overlaps a fixed obstacle.
* 1,852: that common inner square strictly contains one of the three named markers.

For a pose cell with center halfwidths h_x,h_y, midpoint t₀, and full t-width w, take the common inner square at its midpoint pose with half-side (½−h_x−h_y)/(1+w) when positive. The actual center contributes at most h_x+h_y to either candidate-axis displacement; the actual-angle change is at most w because |dθ/dt|≤2, and the extra projection factor is at most 1+w. Thus the stated inner square is contained in every physical square in the cell. The inner square's rational axis is ((1−t₀²)/(1+t₀²), 2t₀/(1+t₀²)). For exact polygon checks, the 45° obstacle is conservatively *shrunk* to a rational diamond of radius 7071/10000 < 1/√2, so any strict collision is conclusive. All inequalities are checked with rational arithmetic. A second verifier independently reads the tree and checks point-to-segment distances, all convex polygon edge projections, or strict point-in-polygon determinants, according to leaf type.

### Competition receipts and limits

The analytically touching 37-square control at exactly 6.74 is **rejected** by pinned v20 on all three input routes: “Overlap undecidable at max precision.” Its exact nonoverlap is established by rational separating axes and an enclosing interval for √(½); a verifier rejection must not be described as a valid submission. The separate hardened control `control37.csv` expands centers by 1+10⁻⁷ and passes raw/default/round-trip at **6.740000574**. It is not the fixed-exterior mathematical certificate, and S13 n37 already scores a shorter **6.5986196092443654**. No actual score offer. The hypothetical n126 extension was **not run**.

### Replay

```sh
sh research_astra_solver/junction/run.sh research_astra_solver/junction/replay local_replay
```

Files: `freeze.json`; `probe.py`, `seed.json` (geometry); `repair.py`, `repair.json`, `control37.csv`; `actual.py`, `exact37.csv`, `exact37.json`; `certify.py`, `tree.json`, `proof.json`; `independent.py`, `independent.json`; `illustration.py`, `junction.svg`; `run.sh`, `README.md`. Optional discovery-only `cover.py`, `pierce.py` explored possible bounds; none of their samples forms part of the proof.
