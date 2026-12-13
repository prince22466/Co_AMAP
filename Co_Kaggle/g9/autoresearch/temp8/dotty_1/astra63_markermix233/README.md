# n233: simultaneous register opening, with paid seats

**Decision: stop.** The dual-axis assembly places 221 hard unit squares versus 213 under its same-catalog single-axis control. At most 225 are possible in the dual finite catalog. Neither 232 with a receiving seat nor 233 was reached. This is a count experiment, not a proposal for a submission row. No subsequent fit, transfer, publication, or upload.

From Co_Kaggle/g9:

    python -B -m autoresearch.temp8.dotty_1.astra63_markermix233.run

An optional last argument is an output directory. Receipt SHA-256: 7ca1c18291b018cf6aedf601ebb0535607092c3c0c685c94681ed254699e2acb. One CPU thread, about 4.6 CPU seconds per recorded replay. The code only hash-checks owned submission 13; no outside geometry, earlier shell controls, n232 poses, or relaxed optimizer were used.

## Why this mechanism

In the diagonal coordinates U=(x+y-C)/√2, V=(x-y)/√2, the original 11×11 register earns only [1,1,1,1,8,8,8,8] marker credits at the material gate, before paying for the remaining axial squares. A unit upright consumes one marker per generic phase. To achieve 233 inside 15.773174593052038, 233−225=8 or more credits are needed on **each** phase. The regular register therefore misses four budgets. Instead of retaining entire rows or columns, remove both outer ranks on each axis. Retain the 7×7 center at integral U,V and four canonical 28-unit upright corner stairs starting at the box corners. At C=15.773168 the gap from the central grain to each deepest upright tip is (C−8)/√2−3.5 = 1.9964598..., just under two. Two parallel units in a stack across those cuts cannot pass. The aim was to stagger their radial contacts while physically preserving the 112 uprights.

The retained 161 account for [157×4,162×4] markers. The remaining 72 units can occupy only [68×4,63×4] markers. The role ledger is 161 + 36 opposite pairs, with no free corner or hidden seat.

## One topology and a matched restriction

Use half-turn pairs of nominal unit seats; no 90-degree repetition is required. Each member is on a radial/tangential chart (r,t) or (−t,r), with 3.99≤r≤5.4 and |t|≤r. The same finite rails are used in both arms:

- Tangential phases: quarter-unit register, post/inter-post phases k/√2, and ±.51 slips around a post. The latter clears the .5 shoulder rather than merely displacing a center a few thousandths.
- Radial placements: central support r=3.5+(cos α+|sin α|)/2, first outer face/wall support on moving out, old 4 and 5, and coupled corner r=|t|. For the outer support take the intersection of the four forbidden projection intervals at each post; pick the nearest lower endpoint along the ray or wall. This generates poses; it is not itself a feasibility test.
- Local slope choices: 0, ±1/8, ±1/3, ±3/4, 1. In particular an added seat may be upright, diagonal or intermediate. Reflected signs are not counted as separate material at the same center.
- The control keeps U integral (V may open), the treatment admits both phases. Each uses the identical occupancy test, domination and selection budgets. No broad center or angle fitting.

## Marker-first admission and physical checks

Build each of the eight 15×15 grids in centered world coordinates with offset ((a+b)/2,(a−b)/2) on integer indices −7…7, using independent signs on (a,b)=(.225,0),(.125,.055) and retaining repeats. Represent interior hits on all eight grids by one 1,800-bit mask. Omit a hit within 1e−5 of an edge, conservatively. Mask hits shared by a candidate and the retained bank, or by two candidate pairs, preclude coexistence before the SAT check. This uses full marker **identity**, not just the scalar sum of credits. There were 24 near-edge omissions in the entire doubled menu, zero in the selected assemblies. The guarded admissions are deliberately permissive; a surviving candidate is not guaranteed compatible with others.

There are 3,862 dual options. Masks discard 487 before host SAT. Guarded wall/host checks leave 2,808. Of 528,340 potentially close option pairs, masks exclude 158,488 (30.0%) before SAT; the remaining 369,852 receive physical pair checks. These are counts of checks avoided, not an end-to-end speed claim. Candidate generation and conflict rejection use nominal C; the 1e−5 margin exceeds all changes in wall, marker, and pair projections under the final common padding. Only pairs closer than √2+1e−8 need explicit SAT. Half-turn symmetry means testing the first member against both members of the other pair suffices.

Construct on the resulting compatibility graph by choosing highest current compatibility degree, preferring fewer marker hits on ties. Repeat once on the graph after contracting vertices whose open neighborhoods are contained in another's; both runs allow at most one explicit one-pair-to-two-pair augmentation. The better hard count wins. These choices give lower witnesses, not a claim of optimality.

Every returned unit is checked again after a common 1.00000025 center-spacing dilation and +1e−6 translation, **without changing unit sides**. For each of 213 and 221, minimum SAT clearance exceeds 2.49e−7 and minimum wall slack exceeds 1.12e−6. All 22,578 and 24,310 pairs respectively and all corners pass. Decimal, Python, pandas default and pandas round-trip v20 paths agree on occupied width 15.7731716932920037.

| Arm | Actual | Upright / diagonal / intermediate | Original 32 inner-ring seats retained | Changed U / V / both off integral | Total credits | Finite cap |
|---|---:|---|---:|---|---|---:|
| Single | 213 | 116 / 81 / 16 | 24 | 0 / 28 / 0 | [2×4,−2×4] | 215 |
| Both | 221 | 124 / 79 / 18 | 14 | 40 / 28 / 22 | [−2×4,−3×4] | 225 |

Here “off integral” refers to the nominal paid outer unit centers, before common padding. The treatment does not contain the old fixed 9×9 grain. Opening both coordinates gained eight actual squares over the restricted arm but worsened both marker-credit families. At 221 only two marker sites per first-family grid and one per second-family grid are left unoccupied. Reaching 233 by addition would require 12 more units producing at least ten and eleven net credits respectively, not just free area.

## Finite upper check

The graph upper check acts on **all** admitted options, before dominance and greedy selection. Each azimuth-ordered cover partitions options into bins of mutually incompatible choices; every bin is checked. One selected pair per bin is the most possible. For the best dual cover (36 bins), split the indices into [0,13), [13,20), [20,31), [31,36). Each block separately cannot be full: repeatedly delete any option lacking a compatible partner in any other bin of the block. Such a deletion preserves every putative full-block selection; an empty bin refutes it. All four blocks run out independently, so at most 32 pairs, hence 161+2×32=225. The control has 28 bins with one impossible full block, hence ≤215. Counts are specific to this generated catalog, its pairing and its retained host, not generic continuum bounds. Only the two actual smaller assemblies, never these upper bounds, are physical witnesses.

