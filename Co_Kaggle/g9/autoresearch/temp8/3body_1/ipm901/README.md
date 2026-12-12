# n901: 46 changed assignments ruled out, 36 single changes still unresolved

**No score gain.** At width **30.50220**, every completed assignment
has an exact obstruction *within its specified support directions and
movement bounds*. There were 23 attempts per arm. No assignment reached
physical refitting. Integer master 24 timed out, so there is no 24th
comparison. This does **not** rule out n901, or even all assignments
in the fixed menu. No n962 layout was read or generated.

The [previous attempt](../weighted901/README.md) timed out on its first
diagnostic. This separately registered follow-up kept the two-second
LP limit, width, source, full constraints and guards. Exact elimination
and an interior-point solver got both diagnostics through. The
[static audit](sealed/audit.json) checks the saved evidence, not a fresh
search.

## What blocked the shrink?

The original linearized system minimizes the largest signed constraint
excess σ at a fixed width. Positive is bad. Dropping both per-coordinate
and angular step limits made essentially **no difference** to this
particular first-order model:

| Fixed original directions | σ | Rows × columns | Nonzeros |
|---|---:|---:|---:|
| Unreduced input | not solved here | 18,216 × 2,704 | 87,316 |
| Within ±.125 xy and ±.004 rad | .0000328464517916644 | 6,860 × 2,213 | 38,288 |
| Without step limits, all original wall/near-pair blocks | .0000328464517912346 | 10,791 × 2,214 | 48,358 |

The unrestricted diagnostic moved by as much as .5282 in one center
coordinate and .4361 rad in yaw. These motions are **not** physically
admissible. The numbers are LP residual levels, not side improvements.
The physically relevant certificate used the bounded model and relaxed
each angular support by the full Taylor allowance. Its original-row
lower bound on σ is **.00002187952200374942**, still positive, using
810 different loaded pairs. It excludes keeping every initial signed
direction, not every possible separating axis.

## Did changed directions help?

| Same menu, limits and solver | Weighted feedback | Frozen first-dual order |
|---|---:|---:|
| Distinct changed assignments checked | 23 | 23 |
| Simultaneous changes in each | 1 | 1–12 |
| Different pairs touched overall | 20 | 12 |
| Certificates with nonzero weight on a replacement itself | 15 | 22 |
| True feasible endpoints | 0 | 0 |

The weighted chooser minimizes the number of changes before breaking
ties by projection deficit. Its necessary bounds kept allowing
single changes, so it never tried a multi-change assignment. The
comparator changed the top q original loads in both native and pivot
order for q=1…11 and one order at q=12. A larger or smaller residual
under these different choices is not evidence that one method produces
better packings.

A *singleton* means changing one pair's assigned normal and retaining
all the others. Test each such label only against the integer inequalities
already saved, without a new LP:

| Required payment | Singletons not excluded | Distinct tile pairs |
|---|---:|---:|
| Original menu | 5,056 | 3,320 |
| Root certificate | 125 | 101 |
| Root + 23 weighted certificates | 37 | 34 |
| Root + all 46 changed certificates | **36** | **33** |

The 25 explicitly tested singletons all fail. Of 5,031 **untested**
singletons, the saved cuts alone exclude 4,995. The remaining 36 have
only met necessary conditions; they are not layouts. No such coverage
claim is made for combined changes. For a certificate on a changed
assignment, returning to an old direction can itself supply payment;
the checker includes it.

## Why these reductions are exact

For each signed pair or wall take the full product of all retained
affine corner tangents. Use the same signed directions, maximum support
at cusps, trust and ±5.665e−6 per-support bound as in
[the original model](../weighted901/README.md).

1. For a bounded problem put L = maxᵣ min_box(Aᵣx−bᵣ). Every possible
   maximum is at least L. Keep the whole block attaining L. Drop
   another block only when every one of its rows is at most L over
   the **entire** box. Never apply this to the unrestricted diagnostic.
2. A tile's angle can be set to zero only if **each** retained incident
   envelope has its minimum there. Check every incidence by testing
   whether the slopes of the maximizing lines straddle zero. The
   Cartesian products make each envelope separable in its two angles.
   Holding all other variables fixed, replacing such an angle by zero
   cannot increase any block maximum. Merge duplicate left-hand sides
   at the most restrictive RHS. In the bounded diagnostic 3,302 pair
   blocks and 120 wall blocks remain before angular folding; 491 angle
   columns disappear. Without trust, no blocks are dropped and 490
   angle columns disappear.
3. Lift each reduced-row weight back to original rows at the same RHS.
   For slopes l≤0≤h at a folded incidence use weights h/(h−l) and
   −l/(h−l), or a unit weight on a zero slope. Use the product of the
   endpoint weights and clear denominators exactly. Check all eliminated
   coefficients cancel, all other coefficients and the RHS are preserved,
   and recompute the bounded minimum from original rows and integer weights.
   No solver-reported dual stationarity is required.

The 15 prerequisite LPs compared a new two-tile wall/cusp toy in full
and reduced form, and rechecked all distinct bounds from the previous
two fixture arms. Maximum σ discrepancy **2.78e−17**. Across all
64 LP solutions, the largest expanded original-row numerical violation
was below **9.90e−10**. The cut proofs use integer arithmetic instead.
The last of 24 integer masters hit its .6-second cap before returning
a tested choice. Total trial CPU: **70.895 s** of 135 s, single thread.

## Static replay

Keep the sibling weighted901 package intact. With the previously
pinned evaluation modules and S13:

    sha256sum -c checksums.txt
    ./run.sh ../../s13.csv sealed audit | cmp - sealed/audit.json

This rebuilds the exact row maps, checks all raw primal vectors against
the full system, tests the integer-weight lifts and weighted payments,
and checks the original three-route source receipt. It reads no hidden
target data and calls no optimizer. The compressed records are
[LP and master receipts](sealed/real.json.gz), [step vectors](sealed/vectors.npz),
[controls](sealed/prerequisites.json) and [progress](sealed/events.jsonl).
The separate trial script targets an empty path; fresh solver timing,
bases or candidate ordering can differ. The successful production
checks here validate **exclusions**, not a new packing.
