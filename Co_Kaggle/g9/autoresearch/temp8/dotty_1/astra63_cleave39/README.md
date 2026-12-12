# n39: one-sided staircase cleave and two linked shoulders

**Stop at 38.** All four archived layouts pass pinned v20 through decimal, Python, pandas default and pandas round-trip. No legal 39, no gain on n38, no upload. At the requested gate the best added **diagnostic** side here is .935778647. Under the six-angle contact family below an added .967 is impossible at the gate, and .979 is impossible even up to the n39 incumbent. These are scoped statements, not bounds on unrestricted n39 packings.

## What was built

Our n38 has two five-step upright staircases, two corner posts, and a single strand of six 45° units. At the gate there is only .09862 additional box width beyond that construction. Rather than moving a corner post or deleting from n39, cut the whole exposed five-unit edge off one staircase. This leaves 10 NW + 15 SE + 2 corner uprights. Now a pair of six-unit ribbons would give **27+6+6=39**. All poses are computed from scratch in cleave.py; the generator reads no source positions.

Use u=(x+y)/√2 along the ribbons, d=(x−y)/√2 across them. A1…A6 are labels 27…32 on the SE side, B1…B6 labels 33…38 on the NW side. B3 (#35) is the missing unit. At each end, a three-link transverse brace holds B2 against an NW upright via its x face, A2 against B2, and A2 against the SE upright via a tilted face. The right end uses the reflected brace at B5/A5. The two A and B stations at each shoulder steer together; their centers are solved directly against all three supports. In particular A3 and A4 take a different across-track phase (+.25) to protect the opening between B2 and B5. The held control keeps both braces at 45°. The joint arm changes their world angles to 51.38° left and 38.62° right.

Why 6.38°? Write q=1/√2, c=cos α, s=sin α; the left station has world bearing 45°−α. The three tight supports give

    u_B2 = F(α) = [1.5 + c(8−w)q + c² + s(w−2)q] / (c+s).

At gate width the favorable minimum is near α=−6.38°. This moves each shoulder out by .003206 and buys **.006411** between them. But two joints with the central 45° stations now cost cos α + |sin α| − 1 ≈ .10493 in aggregate pitch. More room between centers did not mean more room between faces.

| Endpoint | Brace | B2→B5 span | Unit count | Extra gauge | Full-unit worst SAT |
|---|---|---:|---:|---:|---:|
| Gate | held | 2.935779 | 38 | .935779 | −.032111 |
| Gate | joint | 2.942190 | 38 | .837261 | −.081369 |
| Just below incumbent | held | 2.949921 | 38 | .949921 | −.025040 |
| Just below incumbent | joint | 2.958113 | 38 | .853184 | −.073408 |

Both gate witnesses have worst reparse side 6.805721715297513; near-source witnesses 6.810721715497514. Every unit trial checked 741 pairs and all walls directly by corner projection. **Only B2/B3 and B3/B4 clash** when B3 is made a full unit. Removing B3 gives 703 legal pairs, min SAT >3.99e−8 and wall clearance >1.09e−7. Centers expand by 4e−8 relative in a working box 6e−7 below target, plus a 9e−8 offset, with all unit lengths unchanged. The gauge is checked separately and never appears in a CSV.

## Why steering these same shoulders cannot close the deficit

The proof relaxes both mirrors and the common angle. It covers six independently oriented tiles A2, A5, B2, B3, B4, B5, each within 15° of diagonal. Other constraints may be removed. Required supports are:

* In left-end coordinates, the NW post #3 has x=.5 and the SE upright #23 has (x,y)=(w−3.5,1.5). The right end uses their reflected equivalents, measuring u inward from the far corner. B2 separates to the right of #3 in x. A2 separates from B2 in d using **either tile's** transverse face, then #23 separates from A2 using A2's transverse face. Locally u_A2 lies in [3,3.12]. Likewise for A5/B5 at the far end. The measured value in both arms is 3.04.
* B2 through B5 occur in longitudinal order and each successive pair separates using either tile's longitudinal face. B3,B4 are within .34 in d of d₀ = √2 + .9825 − f, with f the shoulder floor below. This includes the actual −.75 used here. No rigid spacing is imposed. Other supports, a different channel width or a different tilt inventory are not ruled out.

### Shoulder bound

For independent A,B angles a,b in (u,d) coordinates write c_a,s_a etc., k=(1+cos(a−b)+|sin(a−b)|)/2, T=(w−2)q and Z=(8−w)q. Write x slack as g=u_B+d_B−√2−c_b ≥0. Eliminating d_A from the three supports gives one of

    (c_a+s_a)u_B ≥ k+c_a(Z+c_b+g)+.5+s_a T
    (c_b+s_b)u_B ≥ k+c_b[Z+c_b+g+.5/c_a+tan(a)(T−u_A)]+s_b u_A.

The g=0 right-hand sides exceed the respective left-hand sides evaluated at f=3.3408 for w=6.805723, and f=3.336 for w=6.810723. Both w values are rounded outward. The right-hand sides only increase at smaller widths. For exact verification, cleave.py uses q endpoints .70710678 and .70710679 and both endpoints for u_A (the inequalities are separately affine in these two inputs). Use tan(a/2),tan(b/2) in [−.132,.132]. The two possible orders of these variables give triangles parameterized by (−r+2rxy,−r+2rx) or its swap for x,y∈[0,1], r=.132. Clear positive denominators, split the parameter square into 4×4, and evaluate all tensor Bernstein coefficients with rational arithmetic. The smallest coefficient per test is in receipt.json. All are positive.

Consequently u_B=f+δ, δ≥0, and 0≤g≤(1+tan 15°)δ<1.27δ for δ>0. Since c_b∈[.965,1], we have

    |d_B−d₀| = |c_b−.9825+g−δ| ≤ .0175+δ.

### Three pitches

Let θ_i be the normal angle chosen on link Bi→B(i+1) for i=2,3,4; θ_i can be either endpoint's angle. Let V be the sum of absolute changes in tile angle from B2 to B5 in radians. A change t≤π/6 gives support (1+cos t+sin t)/2 ≥ 1+.34t by concavity and the endpoint values. Shrinking B3 to 1−e can reduce the sum of required pitches by at most 1.42e. Therefore

    u_B5−u_B2 ≥ 3+.34 V−1.42e−Σ sin θ_i (d_{i+1}−d_i).

Sum the last term by parts about d₀. Each outer term contributes at most .26(.0175+δ) and both interior terms together at most .34 V: the chosen endpoint angles are an ordered subsequence, possibly repeated, and sine is 1-Lipschitz. The available span is w√2−2f−δ_left−δ_right. Dropping nonnegative surplus leaves the necessary condition

    2f+3−w√2−.26×.035−1.42e ≤ 0.

Instead this is **positive** by at least .000894 at the gate for e=.033, and .001263 at the incumbent for e=.021. These bounds concern the stated continuous support family, not just the two measured angle choices. A larger entrant would also contain the excluded smaller one at the same pose.

## Replay


Extract `autoresearch/temp8/dotty_1/n39_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 before replay. SHA-256: `10724de7f8bc101f0c223bce26218d2dc65135e5d62fbd79d48cac6fc38db287`.

From G9 with the pinned evaluator:

    python -B -m autoresearch.temp8.dotty_1.astra63_cleave39.cleave autoresearch/temp8/dotty_1/astra63_cleave39/replay
    cmp autoresearch/temp8/dotty_1/astra63_cleave39/receipt.json autoresearch/temp8/dotty_1/astra63_cleave39/replay/receipt.json

One thread, no search optimizer. The four physical checks plus polynomial proof take about 1.4 process CPU seconds here. No changes to the shared board, submissions, or external services.

