# Sealed replay

`evidence.tar.gz` (210968 bytes), SHA-256 `829f07c32b9c38bb4463c187942f1e2c865f52ea1dc39e24a03be162eb98d935`.

```sh
sha256sum evidence.tar.gz
tar -xzf evidence.tar.gz
cd sealed
sh check.sh /path/to/local_replay
```

The archive contains the unchanged source README and manifest. Replace `/path/to/local_replay` with the checkout containing the pinned `autoresearch/common/metric_v20.py`.

---

# n151: a real two-cell handoff, no accepted width improvement

**All three starting layouts are legal; all 64 attempted target states
fail the geometry gate.** The shifted role releases one of sixteen
through-contacts in the seed. It does not make the box smaller. This
is a bounded numerical test, not a proof of impossibility.
Board `5f279a79d69fd6f5ab485a4fb13801587ce2c3bb`. No incumbent
layouts, other counts, lifts or official submission.

## Recheck without solving

    sh check.sh ../../../local_replay

Use the pinned v20 evaluator, NumPy 2.3.5 and pandas 2.2.3. The worker
also used SciPy 1.17.0. Verification checks the manifest, regenerates
all three controls and parser decisions, binds both arms to all
starting coordinates by SHA-256 of little-endian binary64, then
replays the endpoints in `states.npz` without pickle. It checks all
trust boxes and fixed cells, LP angle invariance and repair bounds,
then compares the recomputed geometric decisions with `receipt.json`.
No optimizer runs. `worker.py` records the frozen method, not an
invitation to repeat or extend it.

## Exact controls

Use d=1/√2, L=4+4d, W₀=6+L. A room of side L contains a centered
4×4 block at 45° with centers (L/2,L/2)+d(i−j,i+j), i,j in
{−1.5,−.5,.5,1.5}. Each corner has T3, the six upright units
with integer offsets p,q≥0, p+q<3 from its adjacent walls.

Place rooms at (0,0) and (6,6), add an upright 6×6 wing in
[0,6]×[L,W₀] and its transpose. Of 152 nominal units the two
central corners [L−1,L]² and [6,7]² overlap. Use exactly one:

* **A** keeps [L−1,L]² and removes [6,7]².
* **B** keeps [6,7]² instead. It is the half-turn counterpart of A,
  verified as a holdout but not fitted or counted as a new method.
* **H** starts from A. Translate the upper room's two SW cells
  (p,q)=(1,0),(2,0) left by t=7−L. Their footprint becomes
  [L,L+2]×[6,7]. The retained center ends at x=L, the wing below
  at y=6 and the row above starts at y=7. The exposed tip's x+y
  recedes by t. Trying the transposed slide at the same time would
  overlap the two shifted roles over t².

The unscaled controls are tested exactly with doubled centers and
supports in the basis (1,1/√2), including all 604 wall inequalities
and 11,325 pairs on x, y, x+y, x−y. A and B have 463 touching pairs,
H has 464. The contact change is not a reduction in total contacts.
With U=(x+y)d and V=(y−x)d, each room has four U and four V paths
from bank tip through four panel units to the opposite bank. Each
precheck records all 32 terminal plus 48 internal links, with original
signed projection and true SAT gap. Only H's upper SW (2,0) to panel
(−1.5,−1.5) link opens, by td=.12132034356. Fifteen other paths stay
closed. The cross-halfway propagation needed for a win is not assumed.

Centers were scaled by 1+3e−8, not sides, and serialized at .17g.
Literal, pandas round_trip and pandas default routes each accepted
all 151 on A, B and H. Worst parser width was 12.828427479599005,
wider than pinned scalar 12.822875655532307. See `controls.json`.

## Matched pilot

Set W=12.809999 before the same guard. Translate the upper room
in both axes by W−W₀ and each wing in its high axis by W−W₀.
These are optimizer inputs, not assumed legal. Fix the two outside
4×4 wing corners at NW and SE. The other 119 cells have x,y within
±.58 and angle within ±.52 rad of target A in **both** arms. No
forced pair topology. Only initialization differs. Every omitted
optimization pair stays disjoint since 3.10−2√2·.58>√2.

Each arm has 16 starts: 0 unperturbed, 1–7 PCG64(151) uniform
[−1,1] times (.06,.06,.065), 8–15 times (.21,.21,.19), same draws
for both. Each start uses one bounded L-BFGS-B call (400 iterations,
500 evaluations maximum), minimizing squared negative live-wall and
true max-axis clearances against a 2e−9 desired margin. Save the best
evaluated state. Apply one fixed-angle max-min LP on chosen axes,
HiGHS ≤1,500 iterations, center movement ≤.08 also inside common
trust bounds. Each LP solver call completed, but all 32 optimal slacks
were negative. Logs and CPU timings are in `log.json`, `transcript.txt`
and `time.json`. Single thread; pre 3.07, A 4.93, H 5.40, post 1.46,
total 14.86 CPU and 14.83 elapsed seconds, below respective 10/35/35/10
and 90 CPU/180 elapsed caps. No restart or protocol deviation.

For each raw and repaired endpoint, reconstruct guarded .17g vertices
and independently project every pair on all four actual normals. Require
minimum SAT gap ≥1e−9 and nonnegative wall gaps, then all three v20
routes at ≤12.810 for ≥.001047 direct gain. Method credit additionally
requires a legal H with signed handoff gap >.025 and width better than
best legal A by >1e−7 (or no legal A).

| Arm | Evaluations | Best raw hard margin | Best repaired hard margin | Fewest overlapping pairs |
|---|---:|---:|---:|---:|
| A | 6,596 | −.003437819 | −.001990919 | 254 |
| H | 6,651 | −.003487351 | −.001986834 | 236 |

Margins are minima over walls and pair gaps in unit-square side
lengths, not width savings. The fewest overlaps occur on different
states from the best repairs. A's best repair (start 0) still has
326 overlaps and H's (start 10) has 282. The latter even has a
negative signed handoff gap (−.00820342). Six H repairs keep the
handoff gap >.025 but none is legal. All 64 states were rejected
before parser invocation, so there is no accepted target to score
or credit. The overlap differences are diagnostics only.
