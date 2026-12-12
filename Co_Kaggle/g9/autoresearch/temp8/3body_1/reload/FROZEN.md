# Freeze: support release versus actually returning all pieces

Before generating or scoring cases. Synthetic fixtures only. No CP/MIP/LP,
continuous fitting, random search, production poses, source submissions,
real score interpretation or extrapolation. One CPU, process cap 30 s
including prereqs and decisions, no extra cases. Exact numbers in Q(√2).

**Physics.** In [0,W₀]² with W₀=10+2√2, all pieces are true unit squares.
U=axis-aligned, D=45°. Bearings are frozen even when a piece moves.
On a common horizontal or vertical centerline, real minimum pitch is the
sum of the two axial half-spans, 1/2 or √2/2 per piece. A pressurized
train is a fixed upright end post followed by four touching free pieces.
Remove exactly k pieces (IDs, not labels), sliding the remaining pieces
back toward the post, preserving order and line. Other fixed squares:
origin pin [0,1]²; two reserve posts with outer x or y edge W₀−5/4 and
other center coordinate 4.5; two upright end stops per transverse empty
bay. No free rotations or off-rail vacancies. This compares simultaneous
hard endpoints, NOT swept-path insertion feasibility.

For train r with slack a_r, first free piece starts at coordinate
b_r=W₀−a_r−sum(four projected widths); its post occupies [b_r−1,b_r].
Rail centerlines H₀,H₁ are y=.75,2.50 and V₀,V₁ are x=.75,2.50. Only
H₀,V₀ exist in calibration. A level-j bay, j=0,1,2, has width
2+j(√2−1) between posts; interval starts at x=4.5. Bay y=4.5 for
calibration, y=4.5,6.25 for holdout. Reinsertions are on the horizontal
centerline, touching left post and one another. Each bay can hold at most
two; level j permits up to j diamonds out of two, although even the
smallest can accept *one* diamond by itself. Every removed ID must return
in one joint allocation. Pair IDs in ascending order, choosing the first
legal bay split in lexicographic subset order; equivalent bijections may
not change width. Confirm by full physical replay, not area accounting.

**Calibration: k=2**, H₀,V₀ trains UDDU and DUUD with slacks 0,1/4.
Check all three bay levels 0,1,2: the strongest two-diamond relief must
pass level 2 and fail both smaller levels; the lower width alone must
not pass a failed allocation. Stop before holdout on a calibration defect.

**Held out: k=4**, four rails in order H₀,H₁,V₀,V₁. Each of the four
below is crossed with the FIVE bay pairs (0,0),(0,1),(1,1),(1,2),(2,2).
No tuning, substitutions or held-out extensions. These are paired stress
fixtures, not 20 independent draws; no p-values.

| name | words | slacks |
|---|---|---|
| A | UDDU DUUD DUDU UUDD | 0,1/2,1/4,3/4 |
| B | UUDD UUUU UDUU UUUU | 0,0,1/4,1/2 |
| C | UUUU UUUU UUUU UUUU | 0,1/4,0,1/4 |
| D | DDDD DDUD UUUU DUUU | 0,5/4,1/2,3/2 |

**Identical k, one shot per arm.** IDs 0-based in train/word order.
After each removal, contracted lower side is max of remaining train
ends and the two reserve supports. The dual for this finite envelope
splits unit weight equally over its maximizers, including reserve ties.
Highest weight times removable width first, ties by longer current
train, larger piece width then lower ID (also when eligible weights are
all zero). Recompute after each removal.

* Mixed greedy allows both families H and V, requiring one of each if
  necessary on the last decision.
* Single-family greedy picks the family of the first unrestricted greedy
  choice, and stays in that family.
* Fixed random takes the first k IDs sorted by SHA-256 of UTF-8
  "reload1/name/id" (name=cal for calibration), same mask across bays.
  No resampling for unbalanced or infeasible masks.

Do not inspect bay capacities for selection or retry a failed relocation.
For each mask record deletion-only width, actual complete reinsertability,
and final gain versus W₀ retaining the original on failure (zero credit).
Check every original, deletion and feasible endpoint against every wall
and pair by exact SAT, and confirm preservation of all IDs. Separately
derive the best physically feasible mask from all choose(8,2) or
choose(16,4) removals via the same load and bay feasibility rules and
replay its witness. Oracle only, not a selection arm.

**Falsifier.** The dual-only release rule would count as sufficient on
these toy domains only if every positive deletion-only mixed prediction
reinserted and its total realized gain exceeded both controls on holdout.
Report all four geometries, including failures, hidden second supports
and lower-pressure feasible alternatives. One positive but infeasible
prediction refutes sufficiency. A success still cannot license real work.
