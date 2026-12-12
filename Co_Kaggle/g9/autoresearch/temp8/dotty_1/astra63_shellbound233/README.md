# n233: shell receiving capacity and the corner that cannot be counted twice

These are **bounds on specified guarded registers**, not on the global n233 problem. No fitting, speculative new score, upstream change or upload. All material controls here have fewer than 233 actual pieces.

From Co_Kaggle/g9, run:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD python autoresearch/temp8/dotty_1/astra63_shellbound233/replay.py /tmp/local233

The output directory receives proof.json and the two literal centered controls. Python requires the same v20 dependencies as the repo, and g++ with C++17 on LP64 Linux. Compilation occurs in a temporary directory. Inputs pinned in replay.py include the two 227 controls from astra63_shell233, our own submission_13.csv, and local v20. No network. An exit at the state safety limit or an unclosed DP is not a proof of exclusion. The sole unclosed test is the deliberate wider positive-packing calibration. The recorded proof.json SHA-256 is 37c189e34846aa61492f64e04ea74746f5d31ada411a624a8896caec20b7c6ab.

## Results

| case | nominal C | allowed W at most | retained | free cap | total cap | attained here |
|---|---:|---:|---:|---:|---:|---:|
| shared, s=.004 |15.773170|15.778180|199|28|227|227|
| free_tip, s=.004 |15.773170|15.778180|198|29|227|227|
| centered |15.773170|15.773180|165|56|221|221|
| free_stretch, s=.015 |15.758170|15.758180|198|29|227|not claimed|
| center_stretch |15.758170|15.758180|165|56|221|221|
| wide_control |15.778180|15.778180|165|open|open|233 S13|

The shifted free-tip family cannot be fixed by moving the shared occupant arbitrarily. Its apparent local 15+15 is impossible. In contrast the 9x9 family loses four units at four **coupled** corners, not merely two from treating pairs of sides independently. The unguarded tasks of moving the corners, changing the core grain, or other wholesale recuts remain open. C labels nominal support positions, not a moving wall: upper bounds do not silently re-anchor as W changes. The stretch tests therefore separately re-anchor, and shift the 10x10 core farther (+.015) to avoid the negative seven-rank stairs. The nominal retained sets at W=C are nonvacuous: for example 5.5-s < (C-8)/sqrt(2) on negative faces and 4.5+s < (C-7)/sqrt(2) on positive ones in both shifted tests.

## Chart

Write U=(x+y-W)/sqrt(2), V=(y-x)/sqrt(2), with raw box [0,W]^2. The walls are |U|+|V| <= W/sqrt(2). The chart refers to this coordinate system; S13 is already centered, so no additional translation there.

* Shifted base: 100 diagonal squares (local bearing 0 mod pi/2) at (i+s,j+s), -5<=i,j<=4. Optionally add one shared tip at (5+s,5+s).
* Centered base: 81 diagonal squares at (i,j), -4<=i,j<=4, no tip.
* Stair posts: local bearing pi/4, nominal centers (a(C-i-j-1)/sqrt(2),(i-j)/sqrt(2)) and swaps, i,j>=0, i+j<depth. For a=+1 use depth 6; for a=-1 use depth 7 shifted or 6 centered. This is 98 or 84 more held pieces, respectively.
* Each held role independently may shift by .0001 in **each** local coordinate and rotate by .0001 rad modulo pi/2. Such a unit contains its nominal square of side .9996 since .9996(1+.0001)+2 sqrt(2)*.0001<1. The proof uses only these smaller nominal obstacles. Consequently their symmetries remain valid even though the actual held poses need not be symmetric.
* Every additional square can be anywhere, with any independent bearing, no seam assignment, no specified row, and no contact graph. In particular removing the shared tip releases it completely, not within a fixed neighborhood.

Two-half tests partition centers by U>=V or V>=U; by swapping the coordinates each half uses (X,Y) with Y<=X. This is the entire half including negative coordinates, not only the thin region one expects to be useful. In four-sector tests take X>=|Y| and its 90-degree rotations. Assign boundary centers once, relax each subproblem to the closed domain. For each half/sector, sort centers by nondecreasing Y, breaking ties arbitrarily.

## Arithmetic and covering states

All SAT projections below are necessary tests using smaller contained squares, not sufficient conditions. The 56 angular bins are a cover of a continuum: modulo pi/2 take [-pi/4,pi/4], swept by contiguous positive and reflected angle cells out to .78539817. replay.py checks the endpoint using Machin's identity with alternating-series errors. With midpoint alpha and half-width beta, every such unit contains a square at alpha with side 1/(cos(beta)+sin(beta)). Round that side down. Sine/cosine bounds are integer intervals at scale 10^24, Taylor through degree 25 on [-1,1] with omitted error below 10^-24; square roots of integers for diagonal data. All free cells pair in the order +alpha,-alpha.

C++ uses integer scale M=10^7. Centers vary **continuously** in X slabs covering [-12,12] (coarse .10, nominal .02, fine .001 near critical radii), not at mesh nodes. A state is one X slab and one angle bin plus a union of allowed closed Y intervals. For two midpoint squares A,B with sides qA,qB, on either A axis n the SAT radius is

    R = (qA + qB*(|eA dot eB|+|eA cross eB|))/2,

and swap A,B on the other two axes. Legal positions require some |n dot displacement| >= R. Components of the nominal normals and obstacle coordinates are rounded with error <1/M apiece. The sum of dot and cross absolute values changes by <=(8+4/M)/M. Axis projection error from two coordinate differences of magnitude <25 is <=50/M; rounding a held center costs <3/M. Offsets in check.cpp are rounded **down** and further reduced by 80/M, covering these losses. Products have scale M^2, signed int64: the relevant coordinates are <25, against axes of magnitude at most 1, so products and sums are safely below 2^63. DP values and costs are capped at 30M, and their sum fits int32. Wall support for (1,+/-1) is q*max(|cos alpha|,|sin alpha|); using q*cos alpha rounded down with a further 8/M allowance relaxes this wall. For a slab [l,h], allow |Y| <= relaxed wall minus min |X| over the slab, Y<=h, and for four sectors Y>=-h.

For each obstacle, use normals (c,s) flipped to s>=0 and compute a=min c*dx, b=max c*dx over the X slab. For s>0, guaranteed interior overlap along this normal occurs throughout the open interval

    ceil((-R-a)/s) < dy < floor((R-b)/s),

where rounding is in integer-grid coordinates for the interval endpoints, not for dy. For s=0 require a>−R,b<R. Intersect the four open intervals, remove this forbidden region, and preserve ties. Ignoring remote obstacles relaxes the test. This is red()/slice(). Any genuinely legal pose therefore has a covering state.

## Sorted-chain transfers and tips

For consecutive states i,j, use dx=Xj-Xi and dY=Yj-Yi>=0. For each signed-up normal, compute a,b as above over both slabs. If a<=-R or b>=R the relaxed cost for this axis is zero. Otherwise the negative separation is impossible and dY must be >=floor((R-b)/s) for s>0; s=0 offers no escape. Minimum over all four axes gives the necessary gap Gij. Initialize d1_j=min allowed Y of state j. Then

    d(k+1)_j = first allowed Y in j >= min_i (dk_i + Gij),

or infinity if none. By induction dk_j never exceeds the end coordinate of any true k-chain finishing in state j. Coupled choices of other coordinates and nonconsecutive conflicts are intentionally forgotten. Thus an empty row excludes the count; nonempty proves nothing about feasibility. The 199 case closes at 15 (at most 14 per half), all noncalibration 198/165 tests at 16.

For free_tip the 4,608 terminal states at length 15 must end at Y>=4.4405929. For each terminal i enclose its center by Xi slab times [d15_i,max allowed Yi]. Across U=V the second rectangle swaps coordinates and reverses the second bearing modulo pi/2. Bound all four signed projections over both rectangles. Not one of 21,233,664 ordered pairs survives; even the most favorable projection minus its guarded radius is at most -0.10564765403486. Thus two 15s cannot coexist: at most 29 free, not 30. The same test closes free_stretch.

For four sectors we can go further. Starting with the length-15 terminal profile at one face, transfer to the next face's possible **first** state j. The next local frame rotates by 90 degrees, which leaves square angle unchanged mod pi/2. Its displacement from the previous terminal, with the sign chosen in check.cpp, is (Xi+Yj,Yi-Xj). Flip each normal to c>=0. Let u,w bound s*(Yi-Xj) over the previous terminal and current X slab. If at the smallest Yj the negative branch could work, leave that lower bound. Otherwise require

    Yj >= floor((R-w)/c) - max Xi

for c>0; if c=0 require w>=R. Minimize over prior states and normals; round up only to the next allowed interval as before. Propagate 14 positions on that sector and test 15, using the 14-profile for the next transfer. This is repeated four times; each 15th test dies, including a return to the original face. This last cyclic traversal merely relaxes consistency of the repeat; a physical cycle would supply such a chain with the identical first sector repeated. Consequently between any 15-sector and the next 15-sector in cyclic order there must be a distinct sector of <=13, even if the next 15 is the first one itself. Four sectors total <=56. Tables A,N,P,D,T,B,C record angular summaries, state count/min gap, path profiles, terminal boxes, terminal pair counts/worst scale-M^2 margin, bridge lower endpoints, and crossing 14-/15-profiles respectively. Sentinel 300000000 means unreachable.

## Paid controls

The sibling phase and coupled 227s both pay 199 distinct nominal roles, hence the 198 subset too. For centered tests a closed-form construction pays 81 central diagonal squares, 112 axial posts (seven ranks per corner), four tips at (+/-5,+/-5), and six additional local-axis squares on each face at X=5 and Y=+/-1,+/-3,+/-5 divided by sqrt(2) (division applies to Y only). This is 221, not 233. Decimal construction expands centers by 1.00000025 with 1e-6 offset, then checks the exact written strings. Every saved 221 and 227 has raw interval SAT clearance >2.49e-7 across all 24,310 or 25,651 pairs and wall slack >1.12e-6, one-to-one role matching, and passes decimal, Python float repr, pandas default and pandas round-trip v20 paths. At the wider re-anchored control the actual S13 233 fits all four v20 readers and matches the 165 guarded roles; the relaxation does not close (20-step truncation is not a capacity claim).

**Decision:** Changing the free shell alone cannot produce 233 in these charts. A material candidate must actually leave the retained support chart or change the support inventory; no claim that any specific alternative would suffice.

