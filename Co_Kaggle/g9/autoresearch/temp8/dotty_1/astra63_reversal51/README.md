# n51: an opposed rational pair and two shoulders on one bank

Board 94d14e0. **Park. No n51 candidate; no score gain.** Only owned S13 n50 coordinates were used. The S13 n51 width 7.690355937288498 is the scalar comparison, 7.685355937288498 the material gate W. The reversal makes a genuine new n50 at W. Its count cap below is conditional on the registered frame, not global.

## Physical inventory and one attempted entrant

Coordinates centered at the box center, p=(x+y)/√2, q=(y−x)/√2. In n50 the six-tile left wing #17–22, four middle tiles #23–26 and six-tile right wing #44–49 all point at atan(3/4). Upright #16 sits in the southern notch p=−√2, opposite #43. To vacate that seat without losing its square, reflect the left six and #16 across x=y. This installs #16 next to #36 and puts both extra uprights on the q-positive side. All 32 other uprights stay on the original corner stairs. The raw reflection overlaps #20/#25, #20/#26, #21/#25 by .069524, .122667, .216000. The last two disjoint pairs require at least two deletions; dropping #20 and #21 suffices (hard 48).

To buy both seats back, turn the central four to 45° at p=0, slide their q positions separately, and register #16 and #43 at nominal coordinates (−w/2+1.5, w/2−3.52) and (−w/2+3.52, w/2−1.5), respectively. The two outward wall coordinates remain free; actual values differ from these targets by clearance-scale amounts. A fixed-support LP allowing all twelve wing centers to move still needs roughly 7.70492 with the original 3/4 tilt and its reverse. The active #25→48 central-face pressure includes the 45° vs 36.87° half-support penalty. Reduce it with the closer rational bearing γ=2 atan(7/20)≈38.58009°, unit axis (351,280)/449, and −γ for the reversed wing. This is the first tested half-angle adjustment from 1/3 above the rigid control. One coordinated fit gets all 34 uprights, 12 rational tilts and 4 diamonds back at 7.67122807; the corner posts can move back out to W with the rest untouched.

| Verified arm | Count | Worst of pinned v20 routes | Extra square gauge in #16's old bay |
|---|---:|---:|---:|
| Original rigid bank opened to W | 50 | 7.6853557373 | Original #16 still occupies it |
| Raw reversal minus #20/#21 | 48 | 7.6853557373 | Two lost |
| Reversed, original bearing magnitude + central four | 50 | 7.7049176095 | Already too wide |
| Reversed rational angles + central four | 50 | 7.6712278696 | Compact control |
| Outward registration at W | 50 | 7.6853557373 | .5347092580 |
| Same W, mobile wings and spine | 50 | 7.6853557373 | .5417731918 |

For both W notch tests the same additional upright probe seeks a center in [.20,.84]×[−2.84,−2.16], with local separating faces fixed from a trial gauge at (.54,−2.53). In the second arm the 16 core centers can slide up to .20 per coordinate, spine p=0, q within .119 of ±.5, ±1.5. Physical gauges include all 50 pair checks against the probe and all 1,225 host pairs. **No gauge counts as a unit.** Growing the latter to full size at the same center strikes #13, #14, #15, #17, #20 (worst SAT −.32198333). The LP is only a constructive lower bound on local gauge size, not the exclusion proof.

All six actual hard files passed decimal, Python repr, pandas default and pandas round-trip under pinned v20; minimum SAT and assigned wall margins >9e−8. The original source itself is 7.571428571428577: no n50 improvement is claimed.

## Count guard: the entrant can have any angle

Work in any centered box at most S13's width. Assume the following full-size material:

- 32 upright corner seats in the 3,4,3,4 triangular stairs at nominal width 7.690 (center distances .5,1.5,… from each corner) with independent ±.005 motion per coordinate. Two further upright centers are (−2.345,.333) and (−.333,2.345), each with independent ±.020 motion per coordinate.
- Four 45° squares with |p|≤.01, each q independently within .12 of its own ±.5, ±1.5. Both W specimens meet the above domains.
- On the p-positive side, registered rational wing squares at γ±.004 rad, with unrestricted centers on that side. The p-negative side has −γ±.004 rad. No assigned pairwise contacts, fixed wing counts, or movement boxes for those squares. Reflection in x=−y exchanges the wings and preserves the post domains.
- One more arbitrary-angle unit E anywhere. It suffices to rule out six registered squares R plus E on either side while also bounding the ordinary registered count by six per side. Take p≥0 by reflection.

Use u=(351x+280y)/449 and v=(−280x+351y)/449. An R contains an aligned .995 square since .995(1+.004)<1. E contains an aligned .707 square since 2(.707)²<1. Hence R/R neighbors need max(|Δu|,|Δv|)≥.995; R/E need ≥.851. The integer cover in reversal.py establishes the following necessary bounds for centers against the posts and spine only:

| Kind | u | v | Additional v bounds |
|---|---|---|---|
| R | [.875,2.410] | [−1.480,1.160] | u≤1.670 ⇒ v≤.900; u≥1.845 ⇒ v≥−1.350 |
| E | [.840,2.690] | [−1.800,1.480] | u≤1.713 ⇒ v≤1.250; u≥1.713 ⇒ v≥−1.680 |

Split the R centers into two u slabs. If u_E≤1.713 put the cut at 1.670 and assign E to the lower slab for this argument. Otherwise cut at 1.845 and assign E to the upper slab. With no E either cut works. Either way both R slabs have width ≤.970<.995, so each holds at most three R by v span 2.640<3(.995). In the assigned slab every R satisfies |Δu|≤.845<.851 relative to E. With three R already there, E between them would require R span ≥.995+2(.851)=2.697; E beyond them would require extreme R/E span ≥2(.995)+.851=2.841. But the table gives at most 2.730 in the lower case, 2.840 in the upper. This rules out the seventh square, including cases with a different number or order of wing squares from the physical templates.

Consequently the registered design has capacity **34+4+6+6=50** even with the extra arbitrary-bearing freedom. It requires a different post, spine or wing registration to reach 51.

### Integer cover details

Scale Q=1,024,000, root [−4,4]² covering all eligible centers. A unit center must have |x|,|y|≤3.346 and its in-disk radius .5 must avoid every guaranteed obstacle rectangle. An upright post with movement m contains a fixed concentric rectangle of half-side .5−m. Each central diamond contains a fixed rectangle of half-spans .49 and .38 on p,q. Compute the upper distance from a cell to each rectangle; discard only if less than .5. For R also enforce the necessary separating-axis test of its contained .995 square against each upright post, maximizing coordinate deviations by r+m per axis where r is the cell half-side. On xy the combined half-support is [1+.995·631/449]/2; on uv it is [.995+631/449]/2.

The projection error allowance ⌈1.415r⌉+5 in scaled units covers the spatial cell plus floor division and the rounding of 1/√2 to .707107; |x±y|≤8 and .7071067<1/√2<.7071068. All operations stay within signed int64. Split only if a not-yet-excluded cell fails to establish an entire bound. Log columns: scaled radius, cells visited, possible E, possible R, unresolved E, unresolved R. At r=8000 all R close; at r=4000 all E close. No sample-based or LP failure is used as a certificate.

## Replay


Extract `n51_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `b484995c9225bc22dc0a4a0bb24c00ba09d00cdbdf600fcfab9a9496ee10bcdf`.

From G9 with the pinned evaluator:

    python -B -m autoresearch.temp8.dotty_1.astra63_reversal51.reversal autoresearch/temp8/dotty_1/astra63_reversal51/replay
    cmp autoresearch/temp8/dotty_1/astra63_reversal51/receipt.json autoresearch/temp8/dotty_1/astra63_reversal51/replay/receipt.json

The code sets one CPU thread. Typical runtime about one process CPU second, including all six four-route checks. Different LP versions can choose different tie points. No outside layouts, publication, board or upload changes.

