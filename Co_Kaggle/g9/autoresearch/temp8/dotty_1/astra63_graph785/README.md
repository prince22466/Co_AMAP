# n785 → 730 · exact upper of 729 for the four anchored translations

**The rigid four-anchor model cannot make 730.** The shortest proof divides 2,916 possible nodes into 729 disjoint groups of four, all mutually incompatible within each group. The other 224 of 3,140 nodes fail a generous wall test. This upper certificate is independent of the constructive lane and does not rely on solver optimality. No new packings or scores are claimed by this packet.

## Scope

Read only n785 geometry from pinned submission_13.csv. Normalize the physical lower-left corner of the donor bounding box (approximately −14.346735468726, −14.203444098931) to the origin. Its side is 28.509161605565245. The destination is [0,27.5091626]². A selection of width less than this in the same anchored box is also excluded. A free outer translation or recentering not covered by the motion bounds below is not assumed.

An ID 4*i + sx + 2*sy denotes source square_id i translated by (−sx,−sy), with sx,sy independently 0 or 1. Normally at most one copy of i may be used. No new entrants or replacement labels. The verifier checks all uncovered nodes for wall violation; for every covered clique it checks every pair. A pair conflicts if it shares a source label or if all four separating axes give strict overlap by more than the stated guard. Two certificates do not use even a single same-source edge. The scorer, donor coordinates and competition board are not modified.

## Why these covers are enough

Each row in trial/*.txt is an integer weight followed by the IDs in one clique. Summing the clique inequalities gives at most the sum of weights. A node covered at least d times contributes at least d if selected. No approximation in these sums; no need to know that any graph was complete, that the cliques were maximal, or that an LP achieved its optimum.

| Cover | Nodes | Clique weights | Minimum coverage | Integer cap |
|---|---:|---|---:|---:|
| partition.txt | 2,916 | 729 four-cliques × 1 | 1 | 729 |
| half.txt | 2,916 | 666 four-cliques × 2, 125 four-cliques × 1, 2 triples × 1 | 2 | floor(1459/2) = 729 |
| disk.txt | 2,916 | 729 four-cliques × 1 | 1 | 729 |

**partition:** the closest omitted node overruns the wall by 0.18442455. The least nominal penetration of an in-clique pair is 0.18341440. The disjoint cover remains valid allowing wall overrun 0.18 and pairwise SAT overlap 0.18. All four members of each clique have different source labels.

**half:** same wall guard, and the weakest geometric clash has penetration 0.25017105. This time 24 pair checks involve the same source, so source exclusivity matters. The certificate remains valid with nominal wall overrun 0.18 and overlap 0.25. Hence even independent **0.125 Euclidean center motions** at fixed bearing cannot enable 730. More generally, suppose each center moves by at most r and each square turns by at most e radians. A rotated unit contains a concentric, nominally aligned square of side at least 1/(1+e). Compared to the nominal full unit, wall and pair-support savings are therefore at most

    r + (√2/2) e/(1+e)               and
    2r + ((1+√2)/2) e/(1+e),

respectively. Both remain under these guards for r=0.024 and e=0.20 radians (~11.46°). The calculation allows all permitted movements and turns together, not just rigid bank shifts.

**disk:** each physical square contains a disk of radius 1/2 for any orientation. The closest omitted center is 0.02783709 too close to the wall even for its disk. The largest distance inside any selected clique is 0.99680474. Thus with **arbitrary new bearings and independent center movement of radius 0.0015**, two units in a clique would still have center distance strictly below 1. This disjoint partition also uses no same-source edges.

## Independent arithmetic

verify.py is a Python standard-library replay. Coordinates and angles are read as fractions of the original decimal strings. Trigonometry is evaluated by exact rational Taylor polynomials of degree 16; the input angles have magnitude <1/2 and the omitted remainder is <10⁻¹⁸ per component. The rounded components and raw centers thus have component error <10⁻¹². Half-spans are floored at scale 10¹² and are within 2×10⁻¹². The extremal origin is within 3×10⁻¹² per coordinate, so translated centers are within 4×10⁻¹² per coordinate. Taking differences removes the common origin; even bounding all shift errors independently and using |dx|,|dy|<60 gives projection and support error <2×10⁻¹⁰. All exclusions require an extra strict 10⁻⁸ margin beyond the quoted guards. Integer comparisons alone decide all claims. Floating-point summary values are for display.

The search script used nearby pairs to build sparse proposal graphs, Bron–Kerbosch enumeration of cliques and continuous clique LP duals. Rounding them to integer weights is not itself proof. All omissions, pairs, coverage sums and the strict inequalities are independently rechecked in verify.py.

## Replay


Extract `n730_donor_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `03092107dea189b85790674bfbad24d769e287b5609632a78f256f0d425b9aff`.

From the G9 directory containing submission_13.csv and autoresearch, with assertions enabled:

    D=autoresearch/temp8/dotty_1/astra63_graph785
    python "$D/verify.py" "$D/trial"

Optional regeneration (NumPy/SciPy; use a fresh output directory):

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python "$D/find.py" "$D/replay"
    python "$D/verify.py" "$D/replay"

The archived proof does not depend on regenerating a particular LP basis.

