# Three-mover refill: what is actually ruled out?

**Eight local repairs cannot produce 242 unit squares at side 15.9999.** For
one fixed registration of S13's 241-square donor, we kept 239 squares fixed,
removed two neighboring squares near its largest sampled opening, and tried
to place three unit squares anywhere in the box. An independent integer proof
rules out all orientations and center positions for each of the eight selected
pairs. No submission offer. **This does not rule out a different deleted
pair, moving the retained squares, a translated donor, or n=242 itself.**

## Why this donor, why these eight pairs?

We screened the centered S13 n−1 donors at targets 155, 242, 309, 367, 456,
491, 738 and 794. The search box in each case was the current S13 side (or
fallback) minus 0.0001. A uniform ~0.16 center grid and nine angles estimated
how large an extra square could fit *before* freeing any tile. This is a
sample-based ranking, not a global maximum. N=242 led at side **0.671813**,
with the candidate at (4.40461, 3.60565) and 80°. The source is S13's n=241
layout (side 15.9871170952), not an overlapping full-count start. We slightly
dilated its centers and centered it in the strict box. `normalized_donor.csv`
records the exact resulting coordinate strings; its pinned v20 side is
15.9871173948925981 on all three parsers.

Keep pairs with both source centers within 2.1 of this opening and within
1.55 of each other. Order by sum of their distances to the opening, then by
input index; take the first eight. These are local hypotheses, not a random
or exhaustive sample of the donor's 28,920 possible pairs.

## Search and results

For each selected pair, the bearing menu included 0°, 15°, …, 75°, the removed
tiles' bearings, and the sampled entrant bearing after duplicate removal.
Single-tile feasible-center vertices bound the attainable support in each
signed direction. A pair-support failure is a necessary rejection; a pass never
implies a feasible triple. For surviving angle triples, a continuous-center
MILP enforces one separating face simultaneously for every mobile–mobile and
relevant mobile–frozen pair. The model uses a hard 8e−9 clearance, with a
one-second solver time limit per angle triple. Outcomes:

| Fixed-bearing triplets | Outcome |
|---:|---|
| 479 | No center for at least one requested bearing, numerical filter |
| 460 | One of the three tile pairs cannot separate, numerical filter |
| 3 | Pair filters passed; joint HiGHS MILP returned infeasible |
| 0 | Timeout, error, unverified witness, or accepted offer |

These **942** numerical decisions are not used to prove the all-angle negative.

### Independent all-angle certificate

A unit square contains a disk of radius ½. Any three feasible square centers
must each stay at least ½ from every fixed square and must be pairwise at least
1 apart. `certificate.py` applies that **necessary** condition, independent of
all angle search and optimization:

1. Cover the possible centers `[½, L−½]²` by closed rational grid cells. For
   each cell, discard it only if one fixed square lies strictly within distance
   ½ of *every* point of the cell. The upper bound on distance at the center
   plus a conservative cell circumradius proves this for the whole cell.
2. Construct an undirected graph on the retained cells. Keep an edge whenever
   any two points in those cells might be a unit apart. A cell cannot contain
   two legal centers because its diameter is less than 1. Three legal centers
   therefore require a triangle. **No triangle is an impossibility proof.**
3. Parse decimal input as exact rationals. Bound each written tile angle's sine
   and cosine with rational Taylor polynomials and a Lagrange remainder; round
   coefficients outward in the distance calculation. All grid and graph tests
   use bounded-width integers and squared distances. No floating-point
   estimates, MILP statuses or arbitrary numerical epsilons are accepted by
   this proof checker. Extra retained cells/edges merely weaken the certificate.

All eight graphs are triangle-free: **six** close at cell width 0.08, **one**
at 0.04, **one** at 0.02. Proof inputs are the normalized decimal donor,
`159999/10000` box side, and the listed original square indices. The `.csv`
file SHA-256 is `1e093a680585dbf8e802d11bb28181649a5d3c1aead59c4c047ab0a1a82e7909`.
The output hashes the surviving cells so bounds can be replayed and compared.

## Controls

- **Three genuinely needed.** Start with two misplaced blockers and six fixed
  squares in a 3.0008 box. No disk center remains for a direct insertion. For
  each of the eight one-ejections, the survivor graph has zero edges: no two
  unit squares at any bearings can go back. Releasing both blockers allows
  three unit squares; all v20 routes accept side 3.000799986. This is a
  synthetic recovery, not an offer for nine squares.
- **Pairwise trap.** All three pairs pass support separately in the width-2.3
  fixture. The single three-way MILP rejects the joint placement.
- **Mixed-bearing control.** Withhold two corner squares and a rotated center
  from a formula-generated motif. The solver recovers five squares, three
  parsers valid, with a nonzero bearing.
- **Intact-donor control.** Withhold the three closest tiles of the actual
  n=241 donor (indices 12, 150, 208). The solver receives their bearings but
  not their centers and recovers the original capacity at the same verified
  side on all three v20 routes. The disk graph correctly *does* contain a
  triangle. This is not a score gain.
- An unpruned all-faces MILP agreed with the filtered solver on 24 small
  fixed-bearing test cases (12 feasible / 12 infeasible).

## Reproduce

From the cloud `g9-temp8` checkout:

```sh
sh research_astra_solver/three/run.sh s13.csv research_astra_solver/three/replay local_replay
```

In the repo, pass the S13 CSV, an output directory and the `Co_Kaggle/g9`
metric import root. `three/` must remain beside its parent `cavity.py` and
`transfer.py` modules. One CPU worker; no Kaggle/upload/network calls.
Read `summary.json` for counts, `controls3.json` for v20 evidence, `transfer3.json`
for the eight pairs and numerical statuses, `certificates.json` for exact
checks. To replay **just the proof**, only Python + NumPy are needed:

```sh
python certificate.py normalized_donor.csv transfer3.json proof-replay.json
```
