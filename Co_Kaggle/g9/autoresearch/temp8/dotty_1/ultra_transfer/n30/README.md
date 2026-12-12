# n=30, side 5.98: exact slot restrictions and constructive pilot
**No packing offer or score change.** All generated samples are blind to baseline coordinates. Scope is exactly 25 axis-aligned squares and five nonaxis squares. More-tilted layouts are outside scope. Numerical negative claims apply only to the actual sampled angle pool, margin and optional center/slot constraints.

## Angle-independent restrictions for the minimum-tilt family

Let k=5, L=k+δ=5.98 and take lattice phases φx,φy in (δ,1), excluding the finitely many axis edges. There are exactly k lines each way. Each axis tile crosses exactly one horizontal and vertical lattice line and owns one lattice point; there can be at most k² such axes. With exactly k² axes, all nails are owned. Each horizontal probe hits exactly k axis tiles, since it can hit at most k (one each at the k vertical probe intersections) and the k horizontal probes collectively hit k² axes. The same applies vertically. Along a nail row or column the axis centers are ordered, with consecutive centers ≥1 apart in the row/column direction. An axis center indexed (i,j) consequently lies in [i+.5,i+.5+δ] × [j+.5,j+.5+δ]. These restrictions hold independently of the permissible generic phase.

For a nonaxis square, fold its angle to t∈(0,π/4] and write c=cos(t), s=sin(t), a=(c+s)/2. From the unit line-slice proof in ../README.md, cross-section length at displacement u from its center is 1/c on the plateau and (a−|u|)/(sc) on the tail. No individual nonaxis tile may use more than the remaining δ in any probe line. Hence every mandatory phase band [j+δ,j+1] is at least p=a−δsc from a nonaxis center, by a continuity argument on generic phases. The allowed center coordinate for cell j is
`[j+1+p,j+1+δ−p] ∩ [a,L−a]`,
where j ranges from −1 to k−1. This preserves continuous movement everywhere in an allowed cell, including boundaries. At δ=.98, the maximum interior width is 2δ−√2 because p decreases on t∈[0,π/4]. A single cell therefore has diameter below 1; two inscribed radius-½ disks cannot coexist there.

**Corner exclusion.** Consider the lower-left rotated cell by symmetry. Its center is in [a,δ−p]² and the nearest corner axis center in [.5,.5+δ]². Each separation component is bounded in absolute value by D=.5+δ−a. Every axis separating normal needs support .5+a>D. Along any tilted separating normal the projection is at most D(c+s); this also falls short of .5+a, by ((c+s−δ)²+1−δ²)/2>0. Therefore no outer corner is admissible at **any bearing**, not merely 45°. For a non-corner outer strip, a≤δ−p is necessary. Since sc=((c+s)²−1)/2, this implies c+s≥(1+√(1−δ²))/δ for δ=.98, i.e. tilted angle ≥14.8966°. Both conclusions protect genuine interior and edge cases.

**Phase Hall inequalities.** Each cell's tilt intersects at most the two immediate probe lines in a given direction (one for a boundary strip). All other lattice lines are too far or exterior. Its total chord length across them is at least w(t)=2/(1+c+s), by the unit-spacing proof; every line has residual length δ. For any subset S of probe lines, the sum of w(t) across all occupied cells whose incident line sets lie within S is therefore ≤δ|S|. In particular every probe in each direction must neighbor at least one of the five tiles at n=30, since 5·w(45°)=4.1421>4δ=3.92. A boundary strip holds at most 1 rotated tile and an interior strip at most 2. Treating every tile as its best 45° weight is a sound angle-independent relaxation.

Exhaustive enumeration: after dropping four impossible corners, there are C(32,5)=201,376 initial 5-cell sets. Full probe coverage leaves 64,472. Enforcing the subset Hall inequalities on both x/y leaves **25,552**, or **3,242** up to D4 symmetry. This is a geometric filter, not an existence proof. `phase_audit.py` independently enumerates the masks and revalidates the stored witnesses on all three parser routes.

## Tested construction
Angle codes and selected slot indices are discrete; centers within each option's phase rectangle are continuous. Pairwise SAT separating faces use support bounds and orientation-conditioned binary disjunctions; simple row/column axis ordering bypasses those disjunctions only for axis tiles in the same row or column. The optional fixed-midpoint arm leaves the 25 axis centers free but pins each tilted center to the midpoint of its allowed rectangle. Full-position LP polishing fixes current bearings and separating axes, then moves centers and minimizes bounding side. Validation uses direct CSV decimals, repr(float), and pandas-reserialized CSV through the checksum-pinned scorer. No external packing coordinates are used.

| Arm | Verified result | Limit |
|---|---|---|
| Positive n=10 (also n=5 and n=17) | Recovery from no packing seed: side 3.7071068053 | Toy control |
| n=27, 25 axis + 2 diagonals | Side **5.9428090877**, three routes | Worse than S13 |
| n=30 search, fixed-midpoint arms {45°} and {15°,45°} | Both closed at 27 squares | Numerical exclusion for these restricted pose pools with 3e−6 margin |
| n=30 search, free centers {45°}, maximize occupied slots | 28 squares at **5.9428090877**; no 29 or 30 found in 30 sec | Solver upper bound still 30. S13 n=28 is 5.8244446167 |
| n=30 extension of three internally generated n=28 cells, free centers {45°} and {15°,45°} | Both closed at 28 squares | Only the preserved slot topology and finite angle pools with margin |
| n=30 extension {−30°,30°,45°}, and unseeded mixed finite-angle arms | Timed out without an n=30 solution | Inconclusive, not exclusions |

No evidence supports repeating midpoint or same-three-slot searches. The remaining topology list does support targeting a genuinely different slot pattern, or a separately designed family with >5 tilted tiles. By construction this work cannot say either path fits.

## Reproduce from Co_Kaggle/g9

    export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30.phase_model 10 3.7078 45 12 /tmp/n30-control.json --fraction .5
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30.phase_model 30 5.98 15,45 30 /tmp/n30-centered.json --fraction .5 --maximize
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30.phase_model 30 5.98 45 30 /tmp/n30-free.json --maximize
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30.phase_model 30 5.98 15,45 30 /tmp/n30-extension.json --maximize --keep 0:2,0:3,2:0
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30.phase_audit /tmp/n30-audit.json

Time-capped arms can achieve a different incumbent with a changed binary/library or VM. `audit.json` rechecks actual recorded witnesses independently of whether that same incumbent reappears. Aggregate solver receipts and their decimal witnesses are in `evidence.json`. These are local results, not Kaggle submissions.
