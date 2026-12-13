# n190: pay the two shoulders before accepting the wall contacts

**No 190, no 189 precursor, no score offer.** Co-designing the six contacts beat staggered payment at 3/16 starts at each width, never the best start. In all 16 cases simply charging the union of displaced old seats already gave the final joint count. The best new assemblies held 173; the independent calibration holds 177. A stronger reason to stop is a count cut: even arbitrary new angles and completely mobile upright supports cannot reach 190 if the new tilts are confined to the two width-six cardinal strips about this core. No specific upper limit on their number is assumed.

## A transferable cut based on four disjoint charges

Work inside the open square (−7,7)²; the packing's enclosing side is strictly below 14. The retained array consists of 49 unit diamonds with nominal centers

    ((i+j)/√2, (i−j)/√2),       −3 ≤ i,j ≤ 3.

For now the core is exact, with exclusion region |x|+|y| < R = 7/√2. In addition to this core, allow:
* any number of upright squares, anywhere;
* any number of other unit squares, arbitrary angles, for each of which its **entire** x projection lies in [−3,3] **or** its entire y projection lies in [−3,3].

Assign each such other square once. A square entirely in the vertical strip must be above or below the core; in the horizontal strip, it must be to the left or right. Use either assignment if both apply. No symmetry or associated bank constraints. No need to keep the 64 outer corner labels from the physical test.

Each upright claims exactly one integer crossing (i,j), −6 ≤ i,j ≤ 6. Use a common generic infinitesimal translation if there are boundary ties. The 41 crossings |i|+|j| ≤ 4 are blocked by the core. Hence at most 128 upright seats before paying for the new tilts. On the top, count only the crossings i=−2,…,2 and j≥5−|i|, with 2+|i| available on each vertical probe. These claims are **disjoint** from the three rotated sets: two perpendicular probes in the central five lines intersect inside the blocked core. Every claimed upright in such a column consumes a length-one interval on the corresponding probe above the core.

A unit tilted by folded angle a, with c=cos(a), s=sin(a), cuts *all* the integer-spaced vertical probes together in total length at least

    2/(1+c+s) ≥ 2(√2−1).

Indeed the nearest line is at distance d≤1/2. For d≤(c−s)/2 the chord already measures 1/c. Otherwise sum the two linear portions of the chord profile at d and 1−d, replacing any negative value by zero: the sum is at least (c+s−1)/(cs). This is the displayed bound. The unrotated case uses the generic crossing convention. For an assigned top body all nonzero chord length appears in the five probes. Tangency at x=±3 gives a zero-length chord for any non-axis bearing; a vanishing spill under generic translation disappears in the limit. The strict box leaves room for translation; the integer crossing assignments can be held fixed on a subsequence. No generic perturbation is needed in the actual contact witnesses.

Put k such bodies at the top. On column i the length above the core is 7−R+|i|, so the five probes together have slack S=5(5−R)=.25126266… beyond the 16 upright seats counted here. The top's net gain, **after** losing uprights to their chords, is bounded by

    floor((3−2√2)k + S).

The entire top wedge has area 6(7−R)+9 = 21.30151…, by integrating 7−R+|x| on [−3,3]. Thus k≤21, and even at k=21 the bound is only three. Apply independently to all four disjoint charges: **49 + 128 + 4×3 = 189** at most, not an attained packing. With four additions per arm the bound is 177; with six, 181. In this exact centered case even a net +3 on one side requires k≥17. This argument excludes a true 190th unit within the class, not an arbitrary additional corner tilt.

### Registration, spin and clearance guards

Let the exclusion diamond have center (s,t) with |s|,|t|≤g. In the top formulas the probe length becomes 7−R−t+|i−s|. Summing yields S≤5(5−R)+6g and the wedge area is ≤6(7−R+g)+9+g². All 41 central crossings remain blocked. Two separate extensions work:

* R=7/√2 and g=.024, with a solid core.
* R=3.4915√2 and g=.014, allowing **each** core tile additionally ±.002 xy in world coordinates and ±.002 radians independently from its nominal diamond. The retained tiles themselves must be legal.

For the second extension each tile covers the concentric nominal inset of half-width .496 in its nominal diagonal frame: (.496 + .002√2)·1.002 < .5. Every point of the nominal full core is within .004√2 of such an inset, by clamping to its tile's inset. If a distinct unit reached the smaller exclusion interior, move from that point .012 of the way toward the distinct unit's own center. Travel is at most .012√2/2 < .0085, so the new point remains in the nominal full core and lies at depth at least .006 in the new unit. Since .006>.004√2, there is a positive overlap, a contradiction. This proves an exclusion even with gaps among the 49 old labels.

For both extensions the wedge area stays under 22 and 21(3−2√2)+S stays below 4 (upper values 3.998294 and 3.998398). The same unrestricted-population cap 189 and six-per-arm cap 181 hold. The four-per-arm ceiling relaxes to 181. The executable gate uses exact rational outward bounds, 1.4142135 < √2 < 1.4142136, and checks every k=0,…,21.

At side ≤13.992 there is also a simple near-upright extension: allow ±.0004 rad for every ordinary upright, assume the nominal centered core with individual ±.0002 xy and ±.002 rad, and reduce the strip half-width to 2.998. Inscribe squares of side .9996 in all units, at exact axial angle for the ordinary bank, otherwise at their actual bearings. Dilate about zero by 1/.9996. The width is now <14, strip bounds remain within 3, and core centers remain within ±.002 of nominal since each nominal coordinate has magnitude <4.25. Apply the second extension.

**Implication:** a successful continuation retaining this core would need at least one tilted body extending beyond the central band in **both** coordinates, or a more radical core change. This is not a theorem about free sub-14 packings.

## Real paid handoffs

No imported coordinates. At nominal C=13.999994 or 13.991994 put b=C/2. Use the analytic 49 core, four upright 4×4 corners, and four cardinal work areas |x|≤b−4, 0≤z≤4 where z=b−y is depth inward from the top. Rotated areas do not overlap. The planted arm has 5,5,4,2 upright seats on z=.5,1.5,2.5,3.5; total 113+4×16=177. Every arm is regenerated, not donated.

The deterministic 16 angle starts are α=atan(1/16, 1/9, 1/5, or 3/8), β=±atan(2/9 or 4/9), in that product order (negative sign first). Angles here are in local (x,z) coordinates. A,B each touch the outer wall and one another at the first positive horizontal separating support. A is always outside the prior four-angle/cheap-seed class and shallow, with world |y|>6. The same is true of the other roles' class membership except the deliberate upright shoulder ablation; no center near either (±4.6,±4.6) is used.

* C,D take independent offsets −3/8,…,3/8 in eighths from the wall pair, on the true inward collision envelope of A,B. Their angles are (α,β), (−β,−α), (−α,−β) or (β,α). Reject any mutual overlap.
* E,F support the stack laterally, approaching from opposite sides, at independent depths h(angle), .93, 1.56, 2.13, 2.42, where h is the rotated half-extent. Use (−α,−β) or (β,α) for six true tilted roles, (0,0) for the four-tilt ablation. Contact intervals come from all Minkowski separating axes. The connected contact graph is recorded; mere proximity does not count.
* Register the whole contact set tangentially against the two boundary limits, five equal interior nodes and all individual core-collision interval ends. Keep legal, nonduplicated translations within each offer. No bound relies on this finite sampler.
* For every offer regenerate the paid upright ranks. At a fixed depth subtract all open forbidden x intervals from the wall seat range, including the actual diamond support. Take the leftmost admissible center then advance by at least one, skipping intervals. This maximizes the count for the specified fixed depths by induction on the earliest legal center. Distinct ranks are spaced a unit apart. The full selected placements are checked independently.

Three policies share exactly one candidate stream, CPU, starts and rank solver. **Sequential** lexicographically minimizes old-seat losses at AB, ABCD then ABCDEF before horizontal return. **Oldset** minimizes only the final six-role union of displaced labels. **Joint** maximizes true returned count and then minimizes this union. All use smaller bounding area rounded to 1e−8 and enumeration index as further tie breaks. In particular sequential may compare all continuations of a tied prefix; it is not handicapped by a smaller menu. These comparisons are deterministic, not independent samples. Four identical rotated arm copies give a literal global count. The bound above does not need identical arms.

| Box | exception count per side | legal contact offers | best sequential / joint | joint wins / 16 | median sequential / joint |
|---|---:|---:|---:|---:|---:|
| strict sub-14 | 4 | 122,682 | 173 / 173 | 0 | 173 / 173 |
| strict sub-14 | 6 | 253,194 | 173 / 173 | 3 | 169 / 169 |
| ≤13.992 | 4 | 119,104 | 173 / 173 | 0 | 173 / 173 |
| ≤13.992 | 6 | 245,503 | 173 / 173 | 3 | 169 / 169 |

The 740,483 proposals count offers, not proven distinct packings. The strongest six-role stretch output (seed 11, α=atan(1/5), β=atan(4/9)) touches AB, AC, AD, CE, DF. It loses 4 then 5 then 7 of the old 16 seats cumulatively and returns nine uprights (3,2,2,2). That yields 49 diamonds + 24 new tilts + 100 uprights = **173**. The first paired improvement, zero-based seed 8, shows the mechanism: a 4→6→10 staged loss becomes 4→7→9, accepting one extra interim loss but saving one final seat per arm (161→165). **Oldset ties joint on every start.** The extra final count comes from planning the union of paid supports; no chosen endpoint creates another net upright by sliding the survivors. No continuous optimization followed.

## Replay

From Co_Kaggle/g9:

    python -B -m autoresearch.temp8.dotty_1.astra63_joint190.run
    sha256sum autoresearch/temp8/dotty_1/astra63_joint190/receipt.json

Expected SHA-256 e16ffec711a0613b15328eed023b733f31e9e9254a3495de3b70dfd4ca1d0f90. One thread. Initial and byte-identical repeat: **24.870 / 24.526 process CPU s; peak 98,700 / 98,892 KiB** using process_time and Linux getrusage (no /usr/bin/time installed). Input hashes in run.py; no random search. The compressed all.json.gz files carry all 192 selected endpoint records, including local knot coordinates, payment, hashes, walls, pair and parser results. Together with two planted controls, 194 full checks passed. Representative CSVs sit under best, gap and planted. Center-only padding 1.0000002 plus a .000001 inset in lower-left coordinates keeps actual squares unit-sized. The strict and stretch measured sides are 13.999996599998797 and 13.991996598398798 (representative decimal path); the CSV names round. The minimum padded pair separation exceeds 1.99e−7. Each preserved audit checks the pinned v20 decimal, Python, pandas default and pandas round-trip routes. This is a local geometric result only.


Full receipt is archived as `receipt.json.xz`; replay regenerates the JSON.
