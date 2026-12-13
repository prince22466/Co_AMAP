# n297: paired fork in a re-registered diagonal chain

Board 3c13863. **Park, no score offer.** With either, both or neither lip released at each tip, the best count in the near-diagonal family is exactly 296. This remains an upper bound when the entire chain can break up and all its centers move independently. It is not a global bound for n297.

## What was built

The only pose source is pinned S13 n296 at side 17.707106781186564. Its two opposite 16+15+…+1 staircase banks carry 272 squares; #273 and #136 are upright end caps. The other 22 are at 45° with unit pitch from (1.42893219,1.42893219) to (16.27817459,16.27817459). At W=17.734455512004056 a single-file pure 45° chain can have 24 ranks: its end centers have diagonal coordinate u≥1 and the box diagonal is about 25.08. This replaces the two caps, so it only ties 296. The test was to split a terminal rank into a two-prong fork by removing lip posts. No n297 poses, fitter or external data were used.

Let u=(x+y)/√2, v=(x−y)/√2. Near the upper tip the coordinates are taken after a half-turn. The removable lips are source #152 and #135 at the lower end (mask bits 0,1), #272 and #15 at the other (bits 2,3). The following results count only unit squares.

| Physical control or branch | Upright | Full 45° | Full count | Worst v20 side |
|---|---:|---:|---:|---:|
| Held topology, safety spacing | 274 | 22 | 296 | 17.70711012260792 |
| Both caps replaced, no lip removed | 272 | 24 | 296 | 17.734453312004057 |
| One lip per end, existing 24 ranks plus two **sub-unit** satellites | 270 | 24 | 294 | 17.734453312004057 |
| Same one-lip cuts, paid longitudinal rank, both satellites full | 270 | 25 | 295 | 17.734453312004057 |
| Both lips at both ends, two full split ranks | 268 | 26 | 294 | 17.734453312004057 |

The one-lip aperture lets a second diamond sit beside the tip but not beside the existing second rank at its original pitch. On the 24-rank pitch, shifting the first two diamonds by about .0193 in v makes room for two additional squares of side **.96858** simultaneously; their minimum clearance across the 589 extra pairs was >4.53e−7. They are not full units. To make both full, use 21 central diamonds, flaring the two end ranks by .08, and add two terminal diamonds per end. The terminal centers are approximately (u,v)=(1.10,−.08) and (1.9336,.9336) in a right-opening tip, with signs reversed for a left-opening one. Four physical tip units plus the 21 center units give only 25, not 26. With two lips removed at one end the second rank instead accommodates two full centers at v=±.5. The script adds explicit guard spacing.

The 16 bit masks are all checked. In the table below k,l are numbers of lips removed at either end; exchanging the ends or the opening sides has no effect on the count.

| k,l | Diagonal maximum | Full count |
|---|---:|---:|
| 0,0 | 24 | 296 |
| 0,1 | 24 | 295 |
| 0,2 | 25 | 295 |
| 1,1 | 25 | 295 |
| 1,2 | 25 | 294 |
| 2,2 | 26 | 294 |

Every lower bound is realized by a literal arrangement at W. Every pair and wall was checked; decimal, Python repr, pandas default and pandas round-trip passed pinned v20 on all 16 arrangements plus the unchanged and staggered controls. Five representative CSVs are retained. The other masks regenerate on replay, with their hashes, sides and parser gaps recorded in receipt.json.

## Why these are maxima, even with no chain order

Scope: 17.71≤w≤17.74 (including the n297 incumbent 17.739455512004056), d=w−17. Each retained post stays within .0005 per center coordinate and .0005 radians of its ideal upright position. Every other unit is free **anywhere**, with its own bearing at most 0.5° from a diagonal. No attachment, label order, same pitch, symmetry, or connectedness of the remaining squares is required. This argument does not bound a reorientation of other bank roles or an arbitrary-angle whole packing.

Use a concentric diamond of side z=.99 inside each free unit. This fits because z(1+π/360)<1. Each retained post still contains its ideal axis rectangle inset by ε=.002 on all four sides: (.5−ε+.0005)(1+.0005)<.5. Use these smaller obstacles only for the upper bound. In u,v the diamonds are axis squares; hence for every pair either |Δu|≥z or |Δv|≥z. Wall constraints include u≥z+|v| and u≤w√2−z−|v|.

### The lip opening

By exchanging coordinates and considering either tip by half-turn, take x≥y and x+y≤w. Write r=z/√2, the diamond radius on the x axis. Row j=0,…,15 of the bank occupies unit seats from x=j+1+d through w at j≤y≤j+1. If this lip is released, row 0 starts one unit later. Post insets create gaps of 2ε. When a horizontal slice of the diamond reaches a row by more than ε on each side of its center, it cannot fit in any such gap or to the right of that row against the wall.

At j≤y≤j+1, the nearest slice in the inset row has half-length ≥r−ε, so x≤j+1+d+2ε−r (add one if row 0 is open). For j≥1 and y−j≤r−3ε, the preceding row also gives x−y≤d+2ε−r, unless that preceding lip is open. If y−j≥r−3ε, the current row instead gives x−y≤1+d+5ε−2r. For an intact row 0 use y≥r. Hence the following conservative bounds, evaluated at d=.74:

- Outside an open side's first two rows, |v|≤b=(1+d+5ε)/√2−z<.248. This also bounds the intact side at an open end.
- For an open side with y<2, x≤2+d+2ε−r and |v|≤a=(2+d+2ε)/√2−z<.951. Thus every center has |v|<z.
- On the intact side for 1≤y≤1+r−3ε, and either side for 2≤y≤2+r−3ε, the preceding-row bound improves to |v|≤c=(d+2ε)/√2−z/2<.032. In particular a+c<z.

### At most one extra rank per opened tip

Call a pair a conflict when |Δu|<z. These are not physical collisions: they are the exceptions to single-file spacing. They must have opposite transverse signs and |v₁|+|v₂|≥z. At least one has |v|≥z/2, so it must be in an opening. Write M=√2(2+d+2ε). For this large center,

    z+|v| ≤ u ≤ M−z−|v|,    1.485 ≤ u < 2.396.

Its conflict partner has u<2.396+z and thus min(x,y)<2.395. Its |v|≥z−a>c, so it cannot be in the region from 2 to 2.395 just described. It too lies below 2 in the smaller coordinate, giving the same first inequality, regardless of which lip was open. In particular every conflict belongs to a unique end.

There cannot be two vertex-disjoint conflict pairs at one end. Otherwise there are two positive-v and two negative-v centers. The two positives have u separation at least z (their v separation is less than z). Using the displayed inequality, their two absolute transverse values sum to at most M−3z<z. The negatives obey the same bound. The total is less than 2z, impossible for two conflict pairs. This conflict graph is bipartite, so if it has edges they all share one vertex: remove one vertex per active end and none of these conflicts remain.

The remaining ordered list has at most 24 members, since n such centers need at least (n+1)z of box diagonal and w√2<26z. This proves at most 24 plus one per open end.

### A one-sided fork costs a rank

If exactly one lip is open at an active end, only the opened sign admits a large center. Its possible u interval above is shorter than z, so there is at most one. Choose it as the removed vertex. A residual list of 24 would force its second center measured from that end to have 2z≤u≤w√2−23z<2.32. This center and the removed one have |Δu|<z. On the same transverse side they cannot separate. On the opposite side |v|≤b gives 1<min(x,y)<1+r−3ε, whence |v|≤c, also impossible because a+c<z. A 24-list after removing the full complement of active vertices is therefore impossible whenever a one-sided fork is active. If it is inactive, that end adds no vertex in the first place.

Combining the cases, at most

    24 + 1[k>0] + 1[l>0] − 1[k=1 or l=1]

free diagonal squares coexist with 272−k−l retained posts. The script checks the numerical inequalities by rational bounds for √2 and verifies equality constructively at the target width. The obstruction is not the original center spacing; even completely re-seating those diamonds cannot repay the corner cuts.

## Replay from Co_Kaggle/g9

    python -B -m autoresearch.temp8.dotty_1.astra63_tip297.fork autoresearch/temp8/dotty_1/astra63_tip297/replay
    cmp autoresearch/temp8/dotty_1/astra63_tip297/receipt.json autoresearch/temp8/dotty_1/astra63_tip297/replay/receipt.json

Single thread, about 3.2 process CPU seconds. Receipt SHA-256 cc392f12cbaf6448de7712841b1f5217c8eab4036ea657a17193f477511d85ee. No board, PR or upload changes.

