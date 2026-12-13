# n298 | A paid return needs more than a deletion and one moved square

**Geometry result only.** At W=17.7776 any layout rebuilt from the owned
n299 donor needs at least **three donor roles** outside the following
chart, counting removed roles. Keep any **297** of the 299 original labels.
Each may move independently by ±.12 in both coordinates and ±.0005
radians in bearing, without preserving the old contacts or the old
separating faces. Even those 297 alone require **W≥17.777630758330**.
Keeping 298 labels instead requires **W≥17.779118380872**. Replacing a
missing role by a fresh occupant cannot improve those bounds.

The target is not ruled out in general. In particular a change of grain
angles or a new registration need not satisfy this chart. No submission,
outside geometry or n298 donor was used. The pinned input is the n299
slice (CSV square_id order, zero-based) of submission_13.csv. The reported
n298 incumbent is a scalar comparison, not a pose source.

## Reproduce

From Co_Kaggle/g9:

    python -B autoresearch/temp8/dotty_1/astra63_recoverbound298/replay.py /tmp/primary298.json
    cmp /tmp/primary298.json autoresearch/temp8/dotty_1/astra63_recoverbound298/proof.json
    python -B autoresearch/temp8/dotty_1/astra63_recoverbound298/checkpairs.py /tmp/pairs298.json
    cmp /tmp/pairs298.json autoresearch/temp8/dotty_1/astra63_recoverbound298/pairproof.json

Primary SHA256 0a0faba01a93a4780f2181e026e8e5e1e750d20df4822227a8d6835f447ae73a,
extra 2eba7a1bda6383f808b1876f810250d53fca6d9bea48fd670443db1055917dfe.
One thread, no randomness (seed not applicable). The primary took
3.01 CPU seconds, peak RSS 66,172 KiB; the second 0.92 s, 70,716 KiB.
Optional numerical discovery with find.py and findpairs.py took 1.28 s /
68,800 KiB and 6.78 s / 70,500 KiB on the final settings, excluding
exploratory trials. Both accept one output path. Discovery uses SciPy LPs;
neither an optimizer nor a claimed solver status is needed for either
replay. Python, pandas and the pinned metric are required. No remote work.

## Registration and real positive controls

For each donor center subtract **8.89681849** from each of its two raw
decimal coordinates. Fold angles above .8 radians by subtracting π/2.
The resulting centers and bearings are the anchors; the prospective box
is centered at zero. This explicit convention avoids ambiguity from
floating bounding-box shifts. It differs from centering by the literal
donor extrema by less than 10⁻⁸. There are 55 seats above +.25 rad and
54 below −.25 rad. Shallow bearings are not silently classified as exact
axes by the proof.

First check the centered donor and a 298 control obtained by deleting
#278. Held-out treatment: make the same deletion and translate #280 by
(−.0076,−.108), no other surgery. This is a genuine change of separating
face at #262→280. At the padded donor width the old axial separator changes
from +.000000235 clearance to −.007599767 overlap, while the oblique
alternative goes from −.030755680 to +.011851085 clearance. The other
two axes miss. This pays for the face change with the missing square;
it does **not** solve the width target.

All three tests use a center-only safety dilation 1.0000002. All walls,
pairs, and all four pinned v20 reader routes (decimal, Python float repr,
pandas default, pandas round-trip) pass, each reporting width
17.793640350470519 in the local metric. This is a deliberately wider
control. All moved labels are inside the registered motion bounds.

## Why the support selector matters

A 1,549-row common-half-plane relaxation permits **all 299** at the
target, with a certified simultaneous signed row margin .000218019578.
That is an exact check of the stored integer displacement vector against
these necessary inequalities, not a feasible packing. It mixes mutually
exclusive choices. At #45→82 the relaxed vector fails both actual
branches by >.21998 and >.12143, for example.

Instead force one available separating face in each leaf. Three support
packets suffice initially:

    selector      roles   main grain +/−     width floors for the two faces
    A  45→82       36          9 / 0          17.808345205767  17.779886216352
    B 257→261      52          0 / 19         17.797483164774  17.779118380872
    C 262→280      59          0 / 18         17.791760935996  17.780261000746

A uses upright rails plus part of the positive hand. B and C load the
negative hand through different rails. There is a concrete bypass:
A∩B={128,186}; even if both disappear, C is intact. A∩C={80,92,184};
B does not need these. There is no role common to all three packets.
Together they use only 123 labels. Every single erasure leaves at least
one packet intact. Either face on that packet is still too expensive.

The same three packets exclude 43,694 of 44,551 **two**-label erasures.
The 857 hits in proof.json are only combinatorial survivors; the next
test closes every one:

* The five-selector family adds #89→156 and #136→174 to A/B/C. Twenty-six
  further packets using one binary selector each eliminate 848.
* The remaining nine each have an explicit common integer displacement
  vector satisfying all surviving relaxation rows with **simultaneous**
  choices for the preceding five selectors where present. The same
  vectors still fail the complete list of real separating alternatives
  on 65–74 other tested pairs. Their row margins and a worst violated
  contact are saved in pairproof.json. They are not candidates.
* A fresh #235→260 packet excludes six of those nine. For the other three,
  (63,215), (80,166), (128,156), test #164→174 **together with** #262→280.
  All four combinations of faces on these two selectors have independent
  positive dual margins for each omitted pair. No assumption of independent
  feasibility, or of identical grain registrations, enters this test.

The smallest lower bound among the extra certificates is only .000030758330
above the gate. It is not a two-erasure claim at the wider incumbent.

## What to change in the next physical attempt

A necessary filter for exactly three released labels is to hit every
one of the recorded support packets. This leaves 35,004 / 4,410,549
triples, **not** a list of feasible shapes. For example, with #127 removed,
the only two-label partners surviving the incidence test are

    63 + one of 169,214,215,264,273,288,296,297,298
    80 + 166          92 + 166          166 + 184
    128 + one of 131,156,253

A change in an unlisted triple cannot reach the gate unless another
role also leaves the chart. The obligations are not a recommendation to
reconstruct missing seats one at a time. Every missing seat after the
first must be physically paid back before a 298 is counted.

## Certificate arithmetic

Let δ=.12, r=.0005, q_i,a_i the anchored centers/bearings and e_i the
unknown center displacements. Every proof row is a lower bound

    p·(e_j−e_i) ≥ b,       or      p·e_j ≥ b for a wall.

For a pair write D=q_j−q_i, d=e_j−e_i. If a legal separating normal is
the rotation by |η|≤r of a *signed* nominal normal n, take tangent m
perpendicular to n. Set f to the relative bearing folded into [0,π/4],
g=max(f−2r,0) and R=(1+cos g+sin g)/2. The support sum on that actual
normal is at least R. Consequently a necessary condition is

    n·d ≥ t_n = R − r(|m·D| + 2δ ||n||₁) − n·D.

Indeed, the absolute sine term is at most the subtracted term, the
remaining projection is positive, and cos η≤1. For the registered
distances positivity can also be seen from R≥1 and the sine error <.01.
Enumerate **all eight signed normals**, including the other square's
axes. Discard a direction only if t_n>2δ ||n||₁. The wall counterpart
uses minimum folded angle max(|a_i|−r,0) and the actual box boundary.
Indices 299,300,301,302 are right, left, top, bottom respectively.

For an arbitrary direction p and a remaining normal n, every λ≥0 gives

    p·d ≥ λ t_n − 2δ ||p−λn||₁.

Use the strongest of the finite tested multipliers 0, p·n and coordinate
ratios p_k/n_k when defined and nonnegative. For an unselected pair use
the minimum across surviving normals, a valid shared lower bound. On a
selected pair use only the indicated normal within that branch. The
checker independently regenerates all allowed normals and requires full
branch coverage, including the Cartesian products in the last three
packets. It is harmless for these inequalities or the candidate support
library to be incomplete: they are necessary, never sufficient.

Integer nonnegative multipliers w produce a total right side B and
net coefficients P_i at each label. If

    B − δ sum_i ||P_i||₁ > 0,

the branch is impossible. The expression is evaluated conservatively
via integer directed intervals, with interval scale 10²⁴ and direction,
displacement-vector and multiplier denominators 10¹¹. Trigonometry is
enclosed using Taylor remainders and a Machin bracket for π/2. If the
width increases by h, only wall right sides change, by −h/2 per unit
weight. Dividing twice the positive surplus by total wall weight thus
gives the stated certified width increment. Fields ending in _pm store
floor-rounded values in units of 10⁻¹².

Each certificate uses only the listed labels. When a deletion or a role
escaping the movement chart misses a certificate's union of branch
labels, that certificate still excludes the remaining layout. This is
why an omitted seat can be treated as wholly absent rather than frozen
or charged a guessed replacement size.


Large JSON evidence is stored with .xz suffix; the replay checks the original decompressed bytes.
