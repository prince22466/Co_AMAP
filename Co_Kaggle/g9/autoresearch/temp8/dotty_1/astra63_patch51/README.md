# n51: relocate the self-reflecting stop once

**Parked; not a score offer.** In the original 34-seat pattern, #28 obstructs both ends through reflection. Move exactly that one upright from the lower-right bank (index 3,3) to the opposite upper-left bank (index 2,2). All 34 seats are still paid for. The notch opens, but its replacement splits the lower diagonal belt instead of the middle one. The new capacity limits are not applications of the old occupancy bound.

- With the new upright seats independently movable ±.35 per coordinate, the exact 0°/45° inventory caps at **50 even in side 7.76**. This implies ≤50 at the material gate with ±.30 seat movement and **independent ±.55°** deviations from the nominal angle of every unit.
- At the gate with ±.11 seat movement and exact nominal bearings, the same method tightens to **≤49**. A physical **48** fits at 7.685353897288498; the 49th in this smaller domain is unresolved.
- A separate physical **50** fits at 7.69036996, above the 7.685355937288498 gate and even above the S13 n51 side. It certifies the broad cap is attainable in the broad box; it does not count as a material-gate 50. Neither test supplies a 51st unit.

This is one specific exchange, not a proof against all bank exchanges. No outside poses, publication, upload or additional search. Board 15424b3.

## 1. Geometry and continuous cover

Measure slots in unit steps inward from a corner's horizontal and vertical walls, starting at center distance .5. The outer-to-inner row lengths are now (2,1) bottom left, (2,1) top right, **(4,3,3,1)** top left and **(5,4,4,3,1)** bottom right. The checker verifies the exact one-out/one-in difference from S13. No nominal location, order or identity is assigned to any diamond.

For an exact upright with coordinate freedom ±R, R<.5, the packed row and column force its distances from adjacent walls to be at least its nominal distances: the transverse displacement of consecutive centers is below 1 and they cannot reverse order. Thus slot (i,j) contains the rectangle [i+R,i+1] × [j+R,j+1] in inward wall coordinates. The set of these guaranteed rectangles is symmetric about x+y=w, whether or not the candidate packing is symmetric.

Let r=√2, u=(x+y)/r, m=(x−y)/r, T=rw. For disjoint 45° unit squares either |Δu|≥1 or |Δm|≥1. For the left half, u≤T/2, the new guaranteed rectangles exclude everything outside the following bounds (for the right half use T−u instead of u):

    u>2.4;  −1.74<m<1.23
    m≤−.75        ⇒ u<5.12
    m≥ .25        ⇒ u<4.09
    u≤3.09        ⇒ m<.78

These statements hold in two boxes, (w,R)=(7.76,.35) and (7.68536,.12). For the smaller one we also prove:

    u≥3.621              ⇒ m<.595
    u≥4.81               ⇒ m>−.84
    4.61≤u≤5.26, m<.25  ⇒ m<.08

The larger and smaller covers take 72 and 65 integer leaves, respectively. For a guaranteed rectangle [a,A]×[b,B], the four strict separating-axis overlap tests are

    r a−1 < u+m < r A+1,          r b−1 < u−m < r B+1,
    (r(a+b)−1)/2 < u < (r(A+B)+1)/2,
    (r(a−B)−1)/2 < m < (r(A−b)+1)/2.

Each excluded closed box violates a wall or overlaps one such rectangle everywhere. The code brackets r by adjacent ticks at scale 10¹⁴ and contracts the strict overlap intervals by 40 ticks (projection error below 9). It does not sample a center grid.

## 2. Why 17 diamonds fail after the move

Partition by m:

- A below −.75, now split across two ends.
- B from −.75 included to .25 excluded, now spanning the center.
- C at or above .25, split across two ends.

Within any band the m difference is <1, so sorted centers require unit u spacing. The cover caps A at three per end, B at seven overall and C at two per end. The initial sum is 17. To reach it one must actually combine seven B centers with full C ends.

At a full C end the first center satisfies 2.4<u(C₁)<3.09 and .25≤m(C₁)<.78. The occupied point (2,1) has projected coordinates (3/r,1/r); C₁ cannot contain it in its interior, so u(C₁)≥U₀=3/r+.5>2.621. Seven B centers require u(B₁)<T−2.4−6<2.58. These first centers are within one u unit; hence m(B₁)<−.22. The opposite point (1,2), at (3/r,−1/r), then forces u(B₁)≥U₀ as well: contradiction. Thus seven B centers forbid either full C end, leaving at most 16 diamonds.

## 3. Tighter count under smaller shifts

Sixteen diamonds in the smaller box would require 3+3 A, 6 B and 2+2 C. The first B and C centers still have u difference below one because u(B₁)<T−2.4−5 and u(C₁)≥U₀. Thus u(B₁)≥U₀ at either end. Look at the left half, counting B from the left:

- A₂, B₂ and C₂ are all between u=3.4 and u=4.26. Their m coordinates must be successively at least one apart. Since u(C₂)≥U₀+1>3.621, m(C₂)<.595, so m(A₂)<−1.405.
- The occupied point (1,w−4) is at ((w−3)/r,(5−w)/r). Its m distance from A₂ is below .5; A₂ must lie on its high-u side. Therefore u(A₃)≥(w−3)/r+1.5>4.81, giving m(A₃)>−.84.
- On the other hand U₀+2≤u(B₃)≤T−U₀−3, so 4.61<u(B₃)<5.26 and m(B₃)<.08. This leaves less than one unit in **both** coordinates between A₃ and B₃. Contradiction.

## 4. Relating the guards to the actual gate

For the narrow result pad the gate to 7.68536; ±.11 movement relative to its post-exchange seats remains within .12. For the broad result, a square at angle error |δ|≤.55° contains a concentric square at the nominal bearing of side 1/1.0096. This follows from cos δ+|sin δ|≤1+|δ| in radians. Scale those inner squares and the gate by 1.0096 and pad to 7.76. The resulting maximum seat displacement is at most

    .30×1.0096 + .0096×4.5 + (7.76−1.0096×7.685355937288498) < .35.

All squares in the physical CSVs are unscaled unit squares. Both 48 and 50 passed the four pinned routes; minimum SAT gaps exceed 1.49×10⁻⁸ across each of the 1,128 and 1,225 independent pair checks. The diamond-involving minimum gaps exceed .00111 and .00000099 respectively.

## Replay


Extract `n51_close_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `047c1b1ad73be855229a2238f4cbb2dadcadd3f21db9e44225114afed4db011f`.

From G9 with the pinned evaluator, or set D=dotty_1/astra63_patch51 in the scratch root:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_patch51
    M=autoresearch.temp8.dotty_1.astra63_patch51.patch
    python -m "$M" "$D/trial" --verify --certificate-only
    python -m "$M" "$D/trial" --verify
    python -m "$M" "$D/replay"
    python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/replay"

The adjacent capacity module is used only to identify the original S13 upright seats, not to carry over any old capacity bound.

