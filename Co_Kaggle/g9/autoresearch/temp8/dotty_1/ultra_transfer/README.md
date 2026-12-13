# Temp 8: blind recovery, transfer, and a necessary angular-budget test

Status: method-control successes and a provable pruning test, **no candidate, score gain or Kaggle upload**.

## A sharper exclusion from vertical slices

Normalize box to [0,L]², put k=floor(L), and draw vertical lines x=j+φ for integer j. Any φ in the open interval (L−k,1) puts exactly k lines inside the box. Pick any generic φ there, avoiding lines through vertical tile boundaries (finitely many exceptions). Total occupied cross-section length across these lines is ≤ kL: each line spans L, and strictly disjoint square interiors may not double-count a positive length except on a shared vertical edge, excluded by the phase choice. All parts of all tiles are in the box, so intersections with the other lines of the infinite family are zero.

Fold a unit square's bearing to t∈[0,π/4] by symmetry, and put c=cos(t), s=sin(t), a=(c+s)/2 and b=(c−s)/2. Its vertical slice length at horizontal distance u from its center is 1/c for |u|≤b, (a−|u|)/(sc) for b≤|u|≤a, and 0 outside. This follows by intersecting the two rotated coordinate strips −½≤cx+sy≤½ and −½≤−sx+cy≤½. For 0<t≤π/4, the nearest line has distance v∈[0,½], and the second nearest distance 1−v. If v≥1−a, both slice the tails (because 1−a≥b), so the sum of slice lengths is exactly (2a−1)/(sc)=2/(1+c+s). For v<1−a the nearest slice alone is at least that large by monotonicity. For t=0 every generic phase gives 1 directly. The per-tile bound is attainable for a phase relative to that tile; different tiles need not attain it simultaneously.

Thus **Σ 2/(1+cos(tᵢ)+sin(tᵢ)) ≤ kL is necessary**. In discount form, with d(t)=(cos(t)+sin(t)−1)/(cos(t)+sin(t)+1), **Σ d(tᵢ) ≥ n−kL**. Every axis tile has zero discount; no orientation supplies more than d(π/4)=3−2√2=0.1715728753. At least ceil((n−kL)/d(π/4)) tilted tiles are required when n>kL. Also d is increasing concave on the folded interval: cos(t)+sin(t) is positive and concave; (w−1)/(w+1) is increasing and concave. Jensen gives d(mean(t))≥(n−kL)/n. Bearing budget is more informative than just counting nonzero angles. Neither condition is sufficient.

| n | Desired L | Required aggregate discount | Minimum nonaxis count | Minimum mean folded bearing |
|--:|--:|--:|--:|--:|
| 58 | 7.98 | 2.14 | 13 | 4.578° |
| 75 | 8.9573 | 3.3416 | 20 | 5.629° |
| 138 | 11.99 | 6.11 | 36 | 5.590° |
| 318 | 17.9844 | 12.2652 | 72 | 4.804° |

In particular, exactly 9 tilted + 49 axis-aligned squares at n=58 cannot reach 7.98, even at their best possible angle; they use ≥56.45584 of line length and only 55.86 exists. The computation was not needed for this exclusion. The bound is deliberately restricted to the specified bearing census; it does not rule out 58 squares at this side. For an iterate with a bearing distribution, compare its actual sum to the target, not the current side. Use a sensible numerical tolerance for near-axis classification.

Independent regression: polygon-edge intersection, not the trapezoid expression, across 923 angles × 1,002 tile phases (924,846 summed slice profiles). Maximum error between sampled minimum (including midpoint phase) and formula: 4.14e−13. Generic exact-axis test had zero error. See line_budget.py and line_budget.json; this numerical check is complementary to the proof.

## What prompted this bound

The original experiment adapted [Kallus, Elser and Gravel, *A method for dense packing discovery*](https://arxiv.org/abs/1003.3301) to a finite square, two bearings (0°,45°) and duplicated pair/wall constraints. It starts with synthetic random centers only, not public witnesses or archived poses. At each pair, the exact Euclidean projection over the candidate bearing choices picks the cheapest bearing-embedding change and signed separating axis; centers split any required translation. Walls project via coordinate clipping. Concurrence averages all copies of each tile. RRR uses X←X+β(Pconcur(2Pdivide(X)−X)−Pdivide(X)); its comparison is ordinary alternating projections. The preservation of a fixed *number* of diagonal tiles is a restricted experimental arm, not a discovery of unknown angles.

All-position LP polishing fixes the best relative separation axis of every pair then optimizes the centers and side. The parser tests in experiment.py use direct decimals, repr(float) and the standard pandas read-write CSV route on these individual groups with the same pinned v20 group verifier (not a whole-submission receipt). Hash: 62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703.

Under matched loose-working-box/one-tilt settings and 48 blind starts per arm, RRR recovered gates <2.708 and <3.708 in 3/48 starts at n=5 and n=10 respectively; matched alternating projections achieved 0/48 at both. Under free bearings both methods returned 0/48 at each. At n=17 the one-tilt recovery falls to 1/48 for each initialization (iid or farthest-of-32), and 4.7071068153 is *worse* than S13, a deliberate synthetic gate. Direct n=58 9-tilt transfer at working side 8.12 had 0/8 below 8 for each of the two start schemes; best polished side was 8.82842719, not an offer. The nine-tilt input was the original (weaker) point-count lower bound; the slice proof explains the n=58 failure. All four tight-box n=5 and n=10 comparisons got 0/24 recoveries. Counts are search evidence, not proof of algorithmic superiority at large n.

## Independent finite optimization cross-check

At most k² axis squares can fit in a side-L box (each covers one site of a generic shifted unit square lattice having k² inside the box). If that count is saturated, each of the k² sites belongs to one axis square. Each 45° square must avoid the entire lattice including its extension beyond the box. Thus its continuous center must be in a cell-center L¹ ball of radius 1−1/√2, since its minimum L¹ distance to a unit lattice point is 1−the L¹ distance from the cell center. No two diagonal squares fit in one such ball: the maximum center separation in L¹ is 2−√2<√2. Nail.py searches candidates with freely varying center coordinates, including the outer ring: all (k+1)² cells touching the feasible center range are considered before applying square-wall and ball intersection. At n=58, 60 of 64 candidate cells survive, including 24 edge cells; only four outer corners are geometrically excluded. Reflecting occupancies permits harmless first-moment symmetry breaking. Use a generic grid phase or translate a strict-fit solution slightly within its box to avoid all nail/edge incidences; the fixed symmetric grid used here thus suffices for strict fits. MILP uses 3e−6 margin, so its outputs alone are never proofs about exact contacts.

The MILP rediscovers the n=5/10/17 one-diagonal controls without input coordinates, using ~0.003/0.004/0.011 solver seconds on this VM, and all three parser routes pass. At n=58 it hit the 35-second cap without a solution. That timeout does NOT prove impossibility; the line-slice proof does for that bearing census.

## Reproduction (from g9)

Files for a lean review: this README, dc.cpp, score.py, experiment.py, line_budget.py + line_budget.json, nail.py + nail_{5,10,17,58}.json, verified_summary.json. Reproduction regenerates all per-start records; the summary retains the best checked witness and gate success counts for each run. Temporary per-seed files are not needed.

    export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
    python -m autoresearch.temp8.dotty_1.ultra_transfer.line_budget /tmp/line-budget.json
    python -m autoresearch.temp8.dotty_1.ultra_transfer.experiment /tmp/verified.json
    python -m autoresearch.temp8.dotty_1.ultra_transfer.nail 17 4.7078 35 /tmp/nail-17.json
    python -m autoresearch.temp8.dotty_1.ultra_transfer.nail 58 7.98 35 /tmp/nail-58.json

The new prefilter suggests requiring a substantial distributed bearing budget before releasing/polishing a proposed seed. The present RRR/control results provide no basis for a submission.

### Optional tightening: tune line spacing as well as phase

For h in (L/(k+1),1] and the targets here, take φ in (L−kh,h), avoiding edge coincidences. This puts exactly k h-spaced lines in the box. In the limit h↓L/(k+1), this open interval vanishes, but the **necessary inequality** obtained for every larger h passes to the limit by continuity. An axis tile uses at least one unit of line length. For 0<t≤π/4, the nearest line either slices the plateau (contribution ≥1/c) or the tail. In the latter case the next nearest line, if present, is also on a tail; their lengths sum to (c+s−h)/(sc). If the next-nearest line misses, the nearer tail alone is at least that value. Thus a valid lower bound is the minimum of those two expressions. The tail expression equals 2/(1+c+s)+(1−h)/(sc). Since sc≤½ and 1/c≥1, the maximum effective per-tile discount is no more than max(0,dmax−2(1−h)) where dmax=3−2√2. In particular n=75 at 8.9573 needs **at least 21** tilted tiles and n=318 at 17.9844 **at least 73**; n=58 and 138 remain at 13 and 36.

For a mean-bearing test, let q=max(0,1−2(1−h)/dmax). The effective discount of each tile is at most max(0,d(t)−2(1−h))≤q d(t), because 0≤d(t)≤dmax. Hence for q>0 the necessary unit-spacing discount is at least (n−kL)/q and the same Jensen argument applies. The JSON reports these alongside, not in place of, the simpler unit-spacing thresholds. Independent corner-edge clipping tested the spacing extension at six spacings from 0.925 to 1 with 137 angle values and 1,002 phases each (823,644 further checks).
