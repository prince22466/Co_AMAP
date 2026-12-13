# n242: the two 8-column gains are not additive

No hard 242 or 241 plus a real seat. No n241 or other submission coordinates
are used. Everything starts from a generated arm and its opposite. This is a
family bound for moving phases, **not** an unrestricted packing claim.

## Calibration and independent false join

At C=15.994990 centered, take c=24/25,s=7/25 and A=0 in the formulas
below. Select j=−2,…,5 and every whole wall-legal row k. Fill L and R
columns of 15 uprights (y=−7,…,7; x inward from either wall in unit steps).

| Assembly | Left-tilt | Right-tilt | Upright columns L/R | Total |
|---|---:|---:|---:|---:|
| Single left | 114 | 0 | 2/6 | 234 |
| Single right | 0 | 113 | 6/2 | 233 |
| Naïve join, **illegal** | 114 | 113 | 1/0 | 242 |
| Paid mixed join | 85 | 85 | 2/2 | 230 |

The first two beat a 15×15 axis bank by nine and eight. The tempting sum
225+9+8 fails despite paying for 14 of the 15 old columns. The opposite
grains have **222 strict cross-collisions**, of which 195 have nominal
separation gap below −.04. A matching of 57 of the latter forces at least
57 losses; a cover of 57 resolves all 222. Thus at most 170 of the two
nominal tilt banks coexist, and the 85+85 example attains 170. The 230
total is for the explicit paid refill, not an upper bound on all refills.

For opposite hands at this slope the four separating axes give maximum
absolute projection max(24|dx|+7|dy|,7|dx|+24|dy|)/25. Required projection
is 1.1904. Every matching edge is stable to independent .007 xy and .005
rad motion: the change in gap is bounded by
.014√2 + .005·1.25√2 + .005√2 < .04, using the checked coordinate separations,
unit-normal rotation Lipschitz bound and relative-angle support variation.
Tangencies are not charged as collisions. The three legal examples are
center-expanded by 1.0000002 before decimal evaluation. They pass exact
outward all-pair and wall guards and the four local pinned v20 readers at
15.994992998998. All returned centers are thus full units with positive
clearances. The verifier derives rows directly rather than reading a fit.

## Broader upper certificate

Allow an arbitrary number of upright units at **any continuous centers**.
Each additional unit independently uses one of two slope magnitudes
(c,s)=(24,7)/25 or (12,5)/13, a hand h=±1 with bearing −h·atan(s/c),
arbitrary integers j,k, and a longitudinal amplitude A. Put

    d = 1/(2c), D = (c+s)−s/(2c²), κ = c²−s²,
    τ = frac((7.997495−(c+s)+s/(4c²))/c),
    δ = A κ^(2 max(0,2−k)) · (1 if h=+1 else −κ),
    x = h(D/2 + c(j+δ)),     y = hd/2 − s(j+δ) + k/c.

No register, number of pieces per hand, connectedness, mandatory central
brace, template order, common displacement or number of axial vacancies
is required. Each seat may select its own A from the listed set, then move
independently by ±q in both coordinates and spin by ±a radians. Write
B={−τ/κ,0,τ}, I=[−τ/κ,τ]. The final two rows allow continuous independent
interpolation in both families, with all 5/12 amplitudes on one side of zero.

| Price | 7/24 A | 5/12 A | q | a | Total / minimum charge | Upper |
|---|---|---|---:|---:|---:|---:|
| 0 | B | B | .007 | .005 | 240.895862 | 240 |
| 1 | I | B | .007 | .005 | 241.272461 | 241 |
| 2 | I | [−τ/κ,0] | .001 | .0018 | 240.766009 | 240 |
| 3 | I | [0,τ] | .001 | .0018 | 239.895249 | 239 |

All four cases hold at **any W<16** for exact upright bearings. At
W≤15.995 the uprights may also spin ±.00004 radians. Moving an occupant
outside one chart, for example by changing transverse phase k, does not
prove a new slot exists. In particular with #0 one must take at least two
units outside that class before 242 becomes possible. Under #1 a lone
exception, even at any angle, must consume no more than 272,461,029 of
the remaining marker budget after 241 in-class debits (one unit costs at
least 1,000,000,003). No unrestricted conclusion is implied.

### Joint 2D charge

A finite set of points in (−8,8)² has nonnegative integer weights. Prices
use grid denominator n=21 (first two) or 20 (last two); at least one of
each point's coordinates is an integer. In a hard packing no two interiors
can own the same point. With price 0 the illegal join charges 250,053,616,507
against only 240,895,862,457 available: **634 priced points** would be
double-owned. Each legal example is checked directly against those prices.
The general certificate uses the whole common budget only once.

For an upright unit there is a unique crossing (i,j) of integer lines in
its interior after an arbitrarily small common perturbation avoiding all
ties; strict W<16 allows it. The center is not discretized. The vertical
marker hits at x=i are determined by the fractional part of the upper
endpoint in y: from each pair j−1+t/n, j+t/n, exactly one is hit, the
higher iff t/n is below the fraction. Enumerate all n cuts and take the
cheapest, then the horizontal analogue at y=j. Add their costs to the
crossing weight. The 225 checks exhaust all possible upright locations.
For the extra axial spin allowance, contract the cloud by σ=.99996.
Each near-axis square contains an axis-aligned square of side σ since
σ·1.00004 < 1 and W/σ < 16. Perturbing ties is again safe.

For a signed oblique define longitudinal and transverse coordinates
U=cx−hs y, V=hs x+cy. A nominal slot center satisfies

    V = sD/2+h/4+k,
    U = h(cD/2+j−sk/c)−sd/2+hδ.

Scale back to the uncontracted grid and count all points strictly within
ρ=.5−ε of the nominal U,V, with ε=.0125 for the first two certificates and
.003 for the others. They are guaranteed strictly interior after the
allowed movements, even after contracting the cloud:

    (ρ + (17/13)(q+8(1−σ)))(1+a) < .5.

This strict margin permits a generic tie perturbation simultaneously.
A wall-legal nominal center must satisfy max(|x|,|y|)≤8−(c+s)/2+1.5ε:
translation and angular support variation cost at most q+a<1.5ε.
Consequently |j|≤11 and |k|≤12 suffice; integer/rational guards are in
replay.py. For each projected rank V the checker sorts all weighted points
with |ΔV|<ρ. Intersect the actual closed range of U with the four wall
guards and evaluate the open sliding interval (U−ρ,U+ρ) at its first
allowed center and at **every removal event** on that range. Nonnegative
weights allow no decrease elsewhere. Simultaneous gains and losses at an
event are evaluated with both boundaries open. Thus the continuous A
ranges are covered by exact rational event checks, not samples. No solver
status, presumed join or data from another layout enters this bound.

## Replay

From Co_Kaggle/g9:

    D=dotty_1/astra63_threebound242
    python -B "$D/replay.py" /tmp/threebound242.json
    cmp /tmp/threebound242.json "$D/proof.json"

One process, deterministic, no random seed. Reference replay: 2.07 CPU s,
peak RSS 67,768 KiB. Optional price proposal generation via
python -B "$D/find.py" /tmp/other-prices.json takes about 17.73 CPU s with
peak 172,524 KiB. Price optimization is not needed to replay and can vary
with LP implementation. The receipt pins the exact weights and readers.
SHA-256 of proof.json:
dec1b97fbcd33b4d35253e98f8832460cfc027361524c9bf9eb00696d5f7a1a4.

