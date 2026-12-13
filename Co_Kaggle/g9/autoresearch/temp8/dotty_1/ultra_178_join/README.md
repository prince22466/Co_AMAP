# Owned n178: activating an upright pivot is not a cheap hard band join

Geometric diagnostic of one owned S13 group at side
13.846667192843503, independently replayed through four pinned parser
routes. No donor provenance is inferred. No other packing coordinates
were used. [Ostashev's band-join account](https://ostashev.ai/square-packing/)
motivates checking a mobile junction rather than assuming softening
or changed S13 labels constitutes a join. This is not a candidate or fit.

## What the actual contact graph shows

The 32 tilted labels use one common bearing, **−34.73490026°**, but
split into three contact components with sizes 8/16/8. The aligned
69 already touches two separate components through 78 and 81; its
180° counterpart 158 touches 167 and 170. To activate either as
a tilted bridge, both real hard links must still be there.
We use non-overlap together with signed SAT gap ≤1e−6 to
define a guarded near contact, not mere adjacency of labels.

For a **direct tilted-to-tilted** join without using either pivot,
the two close inter-component cuts have minimum old SAT gap
**.116768304**. Under per-piece Euclidean translation ≤.040
and independent bearing change ≤5°, the only possible direct
links across those cuts are **80–82 and 171–169**. Those are
different endpoint pairs. The remote two outer components have
minimum old gap 8.2335366 and cannot join directly in this tube.
At fixed bearings each link needs at least **.116767304** relative
translation (allowing the 1e−6 contact tolerance); the two
cuts therefore need at least .233534608 summed center travel
among the four distinct labels. When each endpoint may rotate
5°, the credited support increase leaves hard relative approach
at least **.033416863 per edge**, or **.044791756** with r=.0682353511
inradius rounding. Rounding weakens support-based closure here,
even though it can create room to move elsewhere. These are
necessary bounds, not compatible pair moves.

## Both blockers mobile, with and without their actual wall cages

Coordinates below use the original pivot as origin; the other
junction is its 180° mate, with the same local axes reversed.
Hold the adjacent band mates' centers and bearings for this first
table. At either signed angle, the exact two-contact solution near
the origin is unique among **all** real hard SAT face branches.

| Pivot tilt | Connector motion (x,y) | N blocker min Euclidean move | W blocker min Euclidean move |
|---:|:---|---:|---:|
| −5° | (+.04315105, +.01504926) | .0567244783 | 0 |
| +5° | (−.02187198, −.01691820) | .0247570219 | .0635471996 |

The minimum motions in this table allow both blockers **arbitrary**
independent endpoint translations while remaining upright, with
no wall or external-grid obstacles. The two nearest separating
motions are mutually compatible in the **isolated 5-square junction**:
the two band mates and pivot keep true contacts and the two
blockers also clear one another and the mates. That isolated
witness is not a complete n178 motion.

Now keep the actual source walls and intact axial grid chains.
Allow **every chain label and both blockers to translate**
independently by up to .150 in each coordinate, and the pivot to
translate by .150 as well. Grid tiles stay upright, or use the
explicit ±.2° sensitivity bound. For label 69, blocker 65's north
direction passes through seven unit contacts to the top wall,
and 68's west direction through one to the left wall. Both
blockers also have complementary wall-connected axes, so the
allowed southeast motion quadrant is much larger than a frozen
blocker, but excludes outward normal travel. All 64 possible
pairs of signed contact faces are checked, including the second
SAT face at the 81 or 170 contact.

* With upright grid chains, neither ±5° hard join can occur
  even if both band mates also translate independently by
  **.020 per coordinate**, with their original bearings. The
  negative branch remains excluded through .040; the positive
  test at .025 is unresolved.
* If every grid-chain tile and blocker may tilt independently
  by ±.2°, both signs still close at .010 mate motion. Negative
  closes through .030, positive at .020 is unresolved.
* At the exact common grain bearing −34.73490026°, the nearer
  simultaneous-contact center with frozen mates requires
  **.274432707** per-coordinate pivot motion. This exceeds the
  .150 local tube before blockers are considered. At fixed
  common bearing and ±.020 independently mobile mates, the
  .150 tube is still excluded. A 5° activation is therefore
  not evidence of grain-coherent rotation.

For the centered connector and pure outward-axis blocker motion,
5° itself asks **.0416752204** hard, or **.0359877688** rounded at
r=.0682353511. That is not the true cost of simultaneously
retaining both band contacts (table above). At their exact
hard-link centers, the entire allowed mobile-blocker rectangle
is inside the **rounded** exclusion shape for the N blocker
at −5°, and for **both** blockers at +5°. All rounded arc
directions are covered: each rectangle corner is certified within
2r of an explicit point of the contracted Minkowski core;
convexity covers the whole rectangle. This does not claim that
the rounded pilot cannot visit a different shape-dependent
connector center.

## Proof checks and replay

For fixed band bearings and pivot bearing, two active signed SAT
faces give two linear contact equalities. The possible centers
with moving mates are enclosed by a projected uncertainty
parallelogram. Parallel faces are checked separately, and
disjunctions are eliminated by the center tube, another SAT axis
that remains too separated for a contact, or an unavoidable
wall-caged blocker collision. Each link of an intact upright
chain preserves its signed axial separation at least 1; with
±δ grid pivots the required increment loses at most
2(.150)sinδ per link. The outer wall limits the entire chain.
The source-wall and old-gap measurement allowance is 1e−8 and
the local hard contact tolerance is 1e−6.

The independent audit reconstructs all nonzero trig/linear
geometry in directed 53-digit intervals. It checks full pose
contacts locally, the isolated blocker translations, propagated
wall paths, both pivot signs, all candidate direct tilted links,
and exact original source admission. Larger moves, altering
the wall-bank rails, other connector bearings or collective
band rotations remain outside the finite denial. No new n,
fitted pose, or S13 score gain.

From `Co_Kaggle/g9`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_178_join.probe autoresearch/temp8/dotty_1/ultra_178_join
python -m autoresearch.temp8.dotty_1.ultra_178_join.audit autoresearch/temp8/dotty_1/ultra_178_join
```

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_0913/shape-transfer-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `731d71986d0689de6844b268bb91e669dcd083eef5988004c7ad2ff51a0369e0`. The 1.6 MB n26 receipt is generated, not stored; digest is pinned in the compact `outcome.json`.
