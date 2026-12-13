# A pointed lane where two bearings beat every single bearing

**Synthetic result only.** In this chamber six unit squares fit while any
common bearing permits at most five, even with arbitrary translations.
The extra unit persists for a family of lengths. Two lanes share a real
two-unit seam in a square, but lose to a simple grid there. No contest
poses, optimizer, score offer or submission. All contacts allow touching.

## Exact controls

Take an integer p ≥ 2, R = 10/7, d = 1/√2. The chamber is the hexagon

    |y| ≤ 1,   |x| + |y| ≤ p/2 + R.

Fill [−p/2,p/2] × [−1,1] with 2p ordinary upright unit squares. At each
end put a 45° unit square centered at (±(p/2+d+e),0), independently
choosing 0 ≤ e ≤ R−2d. Its L1 radius is d, so the inclined walls hold,
and the inner tip clears the body on the x axis. This gives **2p+2**.
At p=2, check.py checks the six walls and 15 pairs at all four endpoint
choices. The same x separations hold throughout both continuous slides.

The matched upright-only control achieves **2p+1**: translate the whole
upright body by +1/10 in x, and put one more upright square at
(−p/2−2/5,0). Its right edge touches the body; its largest |x|+|y| is
p/2+7/5, below p/2+R. The body reaches at most p/2+11/10.

## Why no single bearing can place another

Upright centers satisfy |y| ≤ 1/2 and |x| ≤ p/2+R−1−|y|. Split the whole
possible x span p+2R−2 into p+1 equal bins (assign boundary ties once).
Each is shorter than one, so two centers in a bin need y = ±1/2 and
three are impossible. With 2p+2, every bin would contain such a pair.
The p+1 centers at y = 1/2 need x span ≥ p, but have only p+2R−3 < p.

For one **nonzero** bearing, by reflection and square symmetry put
c = cos θ ≥ s = sin θ > 0, w = c+s. The support radii on y and either
unnormalized diagonal are w/2 and c, respectively. All centers have
|y| ≤ 1−w/2 and |x| ≤ p/2+R−c. If |Δx| ≤ d, the absolute projections
of the center difference on the two square axes are at most

    sd + c(2−w) = 1 − (1−c)² − s(c−d) < 1,
    cd + s(2−w) = 1 − (1−s)² + c(d−s)
                ≤ 1 − (3/4−d) − (s−1/2)² < 1.

The first is strict since c < 1. The second uses s ≤ d and c ≤ 1.
With identical bearings these are all SAT axes, so |Δx| > d is necessary.
In x order, 2p+2 squares require span >(2p+1)d, but only p+2R−2c is
available. Already 7d > 2+2R for p=2, and the gap grows by 2d−1 each step.
Thus the common-bearing maximum (optimization over **all** common angles)
is exactly 2p+1. This is not a mixed-bearing optimality claim.

## One direct, unsealed interface

Use p=2, e=0 and translate two six-square contents by (0,±2d). Their
actual tiles fit in the square |x|,|y| ≤ 1+2d. Let the slanted sides
be open to new entrants. Place two more diamonds at (±(1+d),0):
each touches the aligned diamonds above and below by L1 center distance
2d and has x support outside the upright bodies. All 91 pair separations
and wall inequalities hold. This is 12 → 14, versus **16** from a grid.

Fourteen is sharp **with the twelve fixed**, even for free entrant
bearings. The following decimal inequalities are outward bounds using
.707 < d < .708. The two upright bodies cover |x| ≤ 1 from y = a to
1+2d and symmetrically below, where a = 2d−1. An entrant centered at
|x| ≤ 1 has a vertical central chord of length ≥ 1 and only 2a < 1 of
space; even at x = ±1 its open chord cannot enter the bodies, since
a neighborhood would overlap. Consider the right side, x > 1, and
take y ≥ 0 by reflection. The incircle implies x,y < 1.916.

* Distance to the upper body is at least .5, so
  (x−1)² + max(0,a−y)² ≥ .25. Thus x > 1.270. If x ≤ 1.375, y < .086.
* Otherwise |x−(1+d)| < .333. The upper right diamond includes the
  vertical segment at 1+d from y=d to 3d. Distance to it must be ≥ .5,
  so y < .336 (as 3d > 1.916).

Consequently every right entrant center is inside the same rectangle
1.270 < x < 1.916, |y| < .336 of diameter < 1. Two unit incircles cannot
fit there. The left side is identical. No inference about other hosts.

## Replay

Run here, standard Python 3, assertions enabled:

    sha256sum -c SHA256SUMS
    python check.py | cmp - receipt.json

The checker evaluates the finite controls in exact Q[d] using integer
normal directions and rational comparisons. It checks the conservative
numerical inequalities used above; the continuous and counting arguments
are given in this note, not established by angle samples.
