# n327 · six mandatory turns and a transverse capacity of seven out of eight

**No score offer.** Pinned S13 n327 has side 18.583782190151947 and the requested material gate is 18.578782190151947. The incumbent has 274 upright units, 16 low-corner and 37 high-grain tilted units. This is a restricted physical preflight on that incumbent only. Neither a legal 327 below S13 nor a 326 with a compatible final unit was obtained. No fitter escalation, outside poses or submission.

## What was measured

All 274 upright units are present in every saved physical test. For a diagnostic stage, add just the 18 tilted units of the six three-square chains below. At source bearings the 292-role stage holds exactly 286 units when all uprights are kept. Turning the 18 to 38.5° clockwise permits all 292. Now restore just eight additional high-grain bearing roles: #77 #89 #64 #71 #62 #68 #66 #69. This **300-role stage holds exactly 299** in the stated envelope. Every choice of leaving one of those eight out fits. Restoring all eight is impossible in that envelope, even allowing the original 18 to take independent angles. This is not a packing result for 326: 27 other tilted roles have never been included in this stage. No claim is made for replacing the eighth by an anonymous square elsewhere.

| Stage | Actual units | Worst saved side, four v20 routes |
| --- | ---: | ---: |
| Six triples at inherited bearing, one omitted per chain | 286 | 18.57878179015195 |
| Six independently permitted triples, all set to 38.5° | 292 | 18.578781790151954 |
| Same plus any seven of the eight transverse roles | 299 (8/8 tests) | 18.578781790151968 |

The source numbering is the zero-based square_id in submission_13.csv. The held test omits #301 #320 #83 #73 #76 #82. The physical checks are feasibility tests with fixed bearings, supplied labels and nearby inherited SAT axes, no variable width or insertion search. Width and radii were not selected from a broad fit. The labels, hashes and projections of saved witnesses are in trial/receipt.json. Minimum signed SAT margin among the 10 witnesses is >0.00004076 and wall margin >0.00000019. Replaying decimal, Python float repr, pandas round-trip and pandas default from saved bytes is recorded in trial/four_route_audit.json. No center expansion was used. These are counts at the n327 gate, not improvements for n286, n292 or n299.

## Scope of the exclusions

Place the box at [0,W]^2 and measure motion from the source file's raw x,y. Proof arithmetic rounds W **up** to 18.578782191, and rounds each nominal center to 1e-9, inflating radii by 1e-8. Upright seats remain upright, with independent movement by 0.20 per coordinate. The tilted roles considered can move by Euclidean radius 0.09. Tilts are clockwise modulo 90°, stated by q=tan(theta/2):

* Each of the 18 can move independently in [0.33945,0.41422], covering 37.5° through 45°.
* The four roles #77 #89 #64 #71 have q in [0.36040,0.36065]; #62 #68 in [0.385580,0.385825]; #66 #69 in [0.386010,0.386260]. This includes independent ±0.01° from the respective incumbent bearings. Only the transverse proof needs those eight.
* The other 27 roles can be removed entirely. All exclusions permit either square to provide a separating face. Releasing a retained seat/role, moving beyond the domain or changing more orientations can evade this result. This proof targets the material gate, **not all widths up to S13**.

## Six chains, not one common release

Two chains point along (cos θ,−sin θ); four along (sin θ,cos θ).

    302 → 301 303 299 → 294       321 → 320 318 316 → 317
    106 →  83  67  54 →  43       113 →  91  73  59 →  46
    118 →  93  76  61 →  48       126 → 100  82  65 →  49

For both coordinates of both terminal seats, a rail of upright units provides a one-sided bound from a wall. Along each ordered rail link the transverse offset is <0.59 before motion and <1 afterwards; the longitudinal order is preserved. The rail step must therefore be ≥1. No rail must actually touch a wall. The four rails per chain are listed in trial/proof.json. They use 155 distinct upright labels and overlap in 31 two-way crossings; no chosen rail system uses one seat for three chains. For instance #258 is shared by the first low and the first high chain. **Changing one upright can invalidate at most two of these six certificates.** At the held bearings and inside the remaining domains at least three seat/role exceptions are necessary even if they can relocate without any other constraint. The 132 three-seat covers recorded in the proof are combinatorial candidates only, not 132 realizable layouts.

In the first two chains let u=(c,−s), v=(s,c), in the latter four u=(s,c), v=(−c,s), with c=cos T,s=sin T at T=2 atan(0.3507043)=38.65197582797…°. The outermost allowed terminal corners, using the rail bounds, give

    u·(end−start) = (W−16)c + (W−17)s = 3 − 0.000000341766835…
    v·(end−start) = D = 0.377720592288…

These terminal corners are deliberately optimistic: the first is moved backward and the last forward in each signed coordinate of every admissible bearing. For a square-vs-upright separation along a tilted axis, measuring from the exposed corner rather than the center subtracts the upright support exactly. The interval fan check rules out all transverse or reversed faces and upright-face alternatives for each of the 24 links. These exclusions use only the single chain's four rails.

**Independent-angle argument.** Write w_i=tan(θ_i−T). Along the oriented four links (corner, center, center, center, corner), let τ_e be the displacement projected onto v. An admissible face supplied by index k on edge e forces its u-projection to be at least

    1/2 + τ_e w_k                                      (end edges)
    1   + τ_e w_k + 0.445 |w_i−w_j|                   (interior).

Indeed the normal is cos(θ_k−T)u−sin(θ_k−T)v. The true two-unit SAT support (1+cos d+|sin d|)/2 for d=θ_i−θ_j is ≥1+0.445 |w_i−w_j|, by Taylor inequalities on |d|<0.14 and sec²(θ−T)<1.021. Dividing by cos(θ_k−T) cannot decrease that support.

Let F(H) sum τ_e times the indicator that the selected face owner is in H, plus 0.445 per internal crossing of H. For each of the four face-owner choices and each of the six nonempty proper subsets of each triple, the integer check verifies F(H)>D. The least excess is >0.03625 even after paying each moving center's entire projected radius whenever incident selected bits differ. F(all)=D and F(empty)=0. Thus if **any** w_i≥0, the sum of the four extras above is nonnegative: positive threshold layers contribute F(H); negative threshold layers with negative set H contribute F(complement H)−D≥0, since the complement is nonempty. The four links would then need at least 3 in u, a strict contradiction. Every retained triple member therefore needs θ_i<T, not just one per triple. That forces all 18 to change from their inherited 39.65076088686…° if every rail and triple role remains.

## Transverse obstruction after all six turns

The key transverse chain and side arms are

    75 → 77 82 89 83 66 69 68 62 61 64 73 71 → 74
    83 → 106       61 → 76 → 93 → 118 .

For this check only, each participating triple bearing can be anywhere from q=0.33945 through q=0.3507043, endpoints included, using the first result. On every link both squares' four signed normals are tested in rational q intervals of length ≤0.000010. The 17 links take **64,720 signed intervals** in total. For each, the cosine/sine box is rounded outward, and the minimum pair support is rounded down. The pair support minimum occurs at a difference-range end or at zero. With center displacement d+z (d is nominal), admissible separator n and fixed test vector m, any valid face forces

    m·z ≥ support − n·d − (n−m)·z .

Bound both subtractions upward over the angular interval, using a radius 2R disk for z between two tilted units and the rail-limited shift box for a post. Discard a face only when its support is impossible; take the weakest remaining lower bound on m·z. The 17 resulting inequalities concern **shared** center motions. Approximate LP weights only propose the integer multipliers. With b_j the scaled RHS and a_j the shift coefficients, proof.py independently checks

    Σ λ_j b_j − max_{shift boxes} (Σ λ_j a_j)·shifts > 0.

The normalized strict excess is 0.0003120174901 (not a side-length deficit). No solver status is a certificate. Thus clearing the six longitudinal loads really is possible in isolation, but adding all eight of these other roles rebuilds a transverse obstruction. Any future attempt retaining these rails would have to move outside the angular or center limits, or structurally reassign at least one of these roles.

## Reproduction


Extract `n327_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `6e7da7e4dd5b1b506fc6876ba796749208a4019ac56280c8e96d9cdc2a6aeaaa`.

From the G9 directory containing submission_13.csv and autoresearch, use a fresh output directory to avoid replacing the archived receipts. The two --verify commands can instead point to the existing trial directory. Proof replay alone needs only the Python standard library.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    D=autoresearch/temp8/dotty_1/astra63_link327
    M=autoresearch.temp8.dotty_1
    OUT="$D/replay"
    python "$D/proof.py" "$OUT"
    python "$D/proof.py" "$OUT" --verify
    python -m "$M.astra63_link327.physical" "$OUT"
    python -m "$M.target318.witness_audit" "$OUT"
    python -m "$M.astra63_link327.physical" "$OUT" --verify

