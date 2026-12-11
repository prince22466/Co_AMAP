# Can the n=37 packing buckle into a smaller box?

**No verified improvement.** The n=37 S13 side is **6.5986196092443654**.
The best measured flex, then refit with low clearance, gave
**6.5986196104433216**, about **1.20e−9 longer** on every pinned v20 route.
It is legal, but not an offer. The experiment is local to one active-contact
branch; it is not a packing optimality proof.

## Why test a second-order mode?

A flat first-order objective need not mean a jammed packing. An entire connected
block can turn/slide in concert, leave every loaded contact unchanged to first
order, but open space at second order. This test computes that coordinated
direction from the contact derivatives. It does not choose a few separator
inequalities to flip, open a cavity, or randomly jiggle individual angles.
N=37 is a smaller untested branch here; a hypothetical 0.01 shorter side would
be worth about 0.00164 directly at this count, not the whole competition gap.

1. Choose one signed SAT face per near pair in the S13 pose. Expand its contact
   into four smooth vertex inequalities, one for each opposing vertex, so a
   face-to-face contact does not rely on a single absolute-value derivative.
   Add container walls. A first-order LP gives the side derivative and a set of
   contact forces (dual multipliers).
2. Compute the nullspace of the full active contact Jacobian. Diagonalize the
   force-weighted contact Hessian restricted to that space to find coordinated
   flex directions. A second arm uses only load-bearing equalities but projects
   each proposal into the cone that cannot penetrate any other active contact:
   these one-sided flexes may *open* unloaded contacts. Match each arm with
   seeded random directions in the corresponding nullspace/cone.
3. For each tested ray solve a second-order LP for coordinated accelerations
   of all centers and bearings (bound 16 per coordinate). First-order-opening
   contacts need not remain equalities. Compare finite amplitudes 0.035, 0.10,
   0.225 after scaling rays to unit maximum center/angular velocity. The final
   center refit chooses separating faces anew from each finite geometry and
   every retained witness must pass all three metric routes.

## Positive control: planted collective hinge plus spectators

Start a 3×3 rigid block of squares at 45°, where its square-envelope width is
stationary, and place two unloaded squares in the spare corners. The spectators
supply irrelevant nullspace directions, so an arbitrary feasible first-order
motion is not automatically the collective hinge. All arms start with the same
geometry and zero first-order descent. Each nontrivial control arm runs six
rays × three amplitudes, followed by the same center refit and pinned v20.

| Method | Best verified side before final precision refit |
|---|---:|
| Unchanged first-order reference | 4.2426411114 |
| Random bilateral nullspace directions | 4.2385749195 |
| Stress-curvature bilateral directions | **4.1989632341** |
| Random one-sided cone directions | 4.2399652756 |
| Stress-curvature one-sided directions | **4.1886700241** |

The best control witness refits to **4.1884392115** at 1e−10 clearance.
This is a planted 11-tile control, not an offer at 11.

## n=37 transfer and stop gate

The first-order LP has zero shrink. Its 166 active vertex constraints leave four
bilateral infinitesimal modes. The largest force-weighted curvature eigenvalue
on that space is only 1.8e−16; three modes are effectively flat and the fourth
has the wrong curvature sign. Relaxing to 51 loaded inequalities does expose
apparently favorable curvature directions, but after projection/correction none
of the tested one-sided directions supports a negative second-order side
coefficient. Six one-sided stress proposals were attempted; only three
nontrivial projected rays survived (all six random ones survived). We ran 64
finite cases including the unchanged reference, versus 73 on the control.
The final exact-byte comparison still favors S13. This is a useful stop gate
for this contact branch rather than a reason to run more amplitudes.

Analytic first/second derivatives were checked in ten deterministic directions;
maximum finite-difference errors were 1.6e−9 and 2.4e−7. The independently
evaluated Hessian quadratic identity agreed within 3.6e−15. Numerical ranks,
dual multipliers, and the 1e−6 active-contact threshold are modeling choices,
not rigorous spectral certificates for every contact branch.

## Replay / review

From `Co_Kaggle/g9` in the repository:

```sh
d=autoresearch/temp8/3body_1/cavity
sh "$d/buckle/run.sh" submissions/submission_13.csv /tmp/g9-buckle-replay .
```

In the repo pass the S13 CSV, an output directory, and `Co_Kaggle/g9` as the
metric import root. Keep the parent solver utilities, sibling `compact/`, and
existing `seam/` geometry. `summary.json` records final parser comparisons and
derivative checks; `control.json` and `real.json` keep each ray, acceleration,
amplitude, and family-winning three-route values. The saved four precision
CSV files are diagnostics, **not submission candidates**. One CPU worker; no
external poses, paid compute or Kaggle upload.
