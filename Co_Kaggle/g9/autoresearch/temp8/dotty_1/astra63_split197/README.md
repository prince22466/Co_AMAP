# n197: paying for a staggered bridge in the n201 staircase

**No 197.** Cutting the required 0.17657 in side length costs **five** seats in both controls; only four were affordable. A two-lane bridge repays six wings but cuts across four more positions. It pays back only two of those four. The resulting **194** is tight if the two middle bridge squares and 186 outer roles are held within the independent ±0.005 coordinate and angle guards below. This is not a bound for unguarded n197, nor evidence of a score change.

From the repository's `Co_Kaggle/g9` directory, run `python -B -m autoresearch.temp8.dotty_1.astra63_split197.run`. Reference replay: 2.33 CPU s, peak 110204 KiB, one worker, no RNG. Receipt SHA-256 `9843174ba98073469f28aeace649fc969032928d6c8e2b5d5a7d68ed0b02d6e2` identical across two runs. Input hashes enforced in source and recorded in the receipt. Only the n201 geometry from owned S13 is read. No target, outside donor poses or full-box fitter.

## Occupied inventory

Nominal target construction C=14.53052690593275, t=C−14. The source n201 has 183 upright, 18 along x=y at π/4 with step 1/√2 in each coordinate. Pull the two outer banks back by L−C on their large coordinate, L=14.707106781186561. Both are exactly regenerated (within the logged conversion precision) as 78 centers (i+½,j+t+½), 0≤i≤j−2, j≤13, and their transposes. All 45 others are charged: the two banks of thirteen terminal steps, eighteen diamonds and one upright corner. Need **41** returned, not 40.

* **Strict:** the 26 steps remain upright and a rephased center line has one 45° unit at (p,p), p=k+½+t/2 for k=0…13. These are isolated diagonal teeth, **not** a contiguous 14-diamond donor subsequence. Total 156+26+14=196.
* **Freeze:** same released inventory. Each step becomes the opposite-handed wing pair (k−1+h,k+1+t−h,+a) and (k+1+t−h,k−1+h,−a), k=1…13, a=.20 rad, h=(sin a+cos a)/2. This seats their outer x and y support lines exactly against the neighboring bank shoulders or walls. At the same p center positions use bearing +.25 rad. Total 156 upright + 40 tilted=196.
* **Bridge:** from freeze remove wing pairs k=6,7,8 and center teeth k=5…8. Keep the 186 others. Use a central pair of 45° units with s=±1 at (C/2+.009s−s/√8, C/2+.009s+s/√8). Their transverse separation is one full pitch with a nonzero longitudinal stagger; extend both lanes one full step (±1/√2,±1/√2) fore and aft along x=y. All six clear the 186. The contact graph in `debits` uses release indices 0…5 for the three wing pairs, then 6…9 for the four teeth. Its union covers **all ten** original poses, checked before counting replacements. Return two upright stops (5.69,5.69) and (C−5.69,C−5.69); each has at least .00792 nominal SAT margin to the host plus rails. Thus 186+6+2=194.

| Saved layout | Full squares | Upright | Pair checks | Padded v20 side |
|---|---:|---:|---:|---:|
| source, calibration only | 201 | 183 | 20,100 | 14.707109522608 |
| strict | 196 | 182 | 19,110 | 14.530529612038 |
| freeze | 196 | 156 | 19,110 | 14.530529612038 |
| bridge | 194 | 158 | 18,721 | 14.530529612038 |

The CSVs use 1.0000002·center+10⁻⁶ without scaling tiles. Exact decimal checks use 10²⁴ interval arithmetic with the pinned trigonometric helper, including every pair and wall. Exported separation ≥1.99999997·10⁻⁷ and wall margin ≥1.09999999·10⁻⁶. All layouts pass the four pinned v20 routes (decimal, Python, pandas default and pandas round-trip) at their own counts. Only the last three are in the target side range.

## Arbitrary returns against just the two middle bridge positions

Let all 186 kept pieces and both middle bridge diamonds move independently ±.005 per coordinate and ±.005 radians. Use [0,14.531]², wider than the target. Free all other seats and allow *any* centers and orientations in the box. Even granting different held motion per collision, there can be at most three free squares on each side of x+y=14.531. Thus ≤188+6=194. This does not depend on having chosen the best end stops, or even keeping the four outer diamonds.

The center search starts at pitch 1/10 with 64 angular bins. Any center must be at least .5 from each wall, so the grid through 14.5 covers the whole possible range. First prune cells using inscribed disks, then the integer test below against every relevant held square and wall. No surviving cell straddles the diagonal (integer checked at each resolution). Therefore any four returns on one side must appear as a four-clique in that side's necessary separation graph. Cell diameters are less than 1. For each vertex, search its neighbor graph for a triangle using greedy independent-set coloring as an upper bound and exact bitset branching. A finite node guard raises rather than silently accepting a cutoff. Retain every vertex of any possible four-clique, subdivide into four centers, double angular precision and repeat. No four-clique survives on either side.

| Pitch | Angle bins | Disk phase | SAT phase | In a possible four-clique |
|---|---:|---:|---:|---:|
| 1/10 | 64 | 488 | 411 | 225 |
| 1/20 | 128 | 837 | 751 | 261 |
| 1/40 | 256 | 996 | 955 | 154 |
| 1/80 | 512 | 596 | 554 | 0 |

After snapping reference centers to J=3,200,000 and sine/cosine components to D=100,000 per unit, tests use integers. Signed 64-bit products are safe: projected-center terms including D have magnitude below 2·18·J·D², and summed squared coordinate differences below 2·(18J)². Grid cells use pitches 1/10 through 1/80 as above. We require the radius-.5 disk to fit walls through the relaxed W=14.531 and outward tests for each inner oriented trial box. Reference-center radial uncertainty fits b/J=32100/J, exceeding sqrt(2)·(.005+.5/J).

For each free orientation cover tan(θ/2) in [0,1] with k equal intervals. At midpoint u=(2i+1)/(2k), round the rational frame ((1−u²)/(1+u²),2u/(1+u²)) to D; the angular error before rounding is at most 1/k. The trial square contains the parallel inner square using these rounded axes with half-coefficient h1/J=.5−ceil(J/(2k))/J−.00002. Indeed its projected half-width on the actual axes is at most (h1/J)(1+1/k+.000011), below .5. The analogous snapped held inner square uses h0/J=.5−32100/J−.00002; its projected half-width plus translation is at most (h0/J)(1+.005+.000011)+sqrt(2)·(.005+.5/J)<.5. The extra .000011 bounds two rounded axis components along a true normal.

If even these inner squares must intersect, so must the units. For integer normal v and perpendicular v', against w,w', the necessary SAT test on v or v' is

    D·(max(|v·Δ|,|v'·Δ|) + ||v||₁·cell_uncertainty)
        ≥ h_v·||v||² + h_w·(|v·w|+|v·w'|).

Try both owners and retain every surviving angle mask. For two free cells, minimize the cross support over the other surviving angles, keeping an edge for either owner; pairs at possible distance ≥sqrt(2) are conservatively retained, while distance <1 is impossible. The cell diameter is always less than 1.

The half-space test is necessary only: two compatible masks need not yield simultaneous positions. Absence of the required graph is conclusive in the guarded bridge family. The construction matches the upper using two outer diamonds and one stop on each side. The two 196 controls are legal witnesses only; the 194 upper does not apply to them.

## Independent terminal-release closure of the mixed 196 control

The middle-bridge exclusion above did not address whether a terminal
could pay one additional seat if rebuilt. The independent
`endcheck.py` retains the mixed 196 tableau, then frees each end
tooth, its wing pair, the next center and one neighboring axis role.
Freeing both sets of five simultaneously leaves 186 anchors, each
independently ±.005 in x/y/radians; the ten replacement squares'
centers and angles are fully unrestricted at W≤14.531. The outward
integer cell test (pitch .05, 128 angle bins) leaves 2,122 center cells.
Their extents lie entirely in one of the opposite half-boxes with
separator x+y=14.531. In each half the necessary separation graph
has no 6-clique. Thus 186+5+5=196 is sharp, attained by the original
mixed 196 control. The eight smaller release cases and the intact
control also cap at 196. Any mixed196 route based on these endpoints
alone must move additional outside material. This is not a bound
on rearrangements that also free other bank roles.

From `Co_Kaggle/g9`:

    python -B -m autoresearch.temp8.dotty_1.astra63_split197.endcheck > /tmp/endcheck197.json
    cmp /tmp/endcheck197.json autoresearch/temp8/dotty_1/astra63_split197/endcheck.json
