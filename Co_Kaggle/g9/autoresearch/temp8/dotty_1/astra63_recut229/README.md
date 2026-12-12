# n229: replace the short end by a second long end

Board 735eb17. **Park: no score offer.** Material width W=15.644818082210202. Pinned n229 side 15.649818082210202. Only n228 poses were read, from the pinned S13 file. The nominally upright class below includes small bearing deviations.

## Inventory and construction

The n228 side is 15.596043116631692. It contains 174 nominal uprights and 54 diagonals. In u=(x+y)/√2, v=(x−y)/√2 the band is 17 transverse rows of three plus a fourth member at three steps. It is not two identical ends: 19 squares have positive folded bearings, 35 negative. The nine rows at u>11.03 account for 29 tilts. There are exactly 79 nominal uprights beyond the middle line and thirteen on it, using k=round(x+y−(S−15)), k≥16 or k=15 respectively. This makes a **count-carrying** hypothesis: two 29-tile long caps plus 2×79+13 uprights would make 229. Relative to the donor, four new tilted roles cost three upright seats.

The top-right cap is retained, spaced for numerical safety. The exterior uprights except the four tip supports #141/212/221/222 are explicitly placed on the two wall grids; the opposite cap is built by (x,y,θ) → (W−y,W−x,−θ). Thirteen middle uprights sit on x+y=W. Negative labels denote reflected roles, not negative IDs in a candidate CSV. The raw construction clears all walls, and 26,099 of 26,106 pair tests. The seven failures involve only ±198, ±199 and ±207 on the seam. The worst overlaps by .23262. These seven are recorded and the raw 229 is **not** counted as valid.

## Results

| Arm | Real full units | Worst of four v20 sides | Extra physical gauges, not counted |
|---|---:|---:|---|
| Original n228, centered and safety-spaced | 228 | 15.596046035840317 | one .52356 |
| Opposing recut, fixed W | 227 | 15.644817682210437 | two .808809 at once (−198 and −207) |
| Recut, 229 with held bearings and additional width | 229 | 15.773270563255242 | none |
| Recut, 229 after one bounded angle release, additional width | 229 | 15.747304719854004 | none |

The two positive sub-unit gauges fit simultaneously with all walls, hosts and each other; numerical minimum pair clearance >3.97e−7. They are **not** equivalent to a full entrant, and the control's demonstrated gauge is not a claimed maximum. The LP takes one signed support ray per pair and permits center motion up to .24 per coordinate. Its scalar variable buys either extra enclosure width for full units or a common size reduction on the two indicated roles. One deterministic, no-restart bearing release for the 58 diagonals and eight tip supports was run on the same recut before a final support LP. All physical layouts were rechecked against every wall and pair and pinned v20 via decimal, Python repr, pandas default and pandas round-trip. No infeasibility or global optimality claim relies on an optimizer. The best recovered full layout is still **.09748664 too wide**.

## A support obstruction through width 15.65

The contact chain on either cap is:

    221 → 141 → 152 → 153 → 164 → 174 → 175 → 186 → 188 → 206 → 207

Use the reflected arm's own coordinates after reflecting back. The test only needs these 22 roles, so the other 207 roles can be rearranged or absent. Each center may move independently in a Euclidean disk around the recorded raw cap: radius .08 except .10 for #221 and .125 for #207. Bearings can vary independently by .001 rad around 0 for #221,141 or −.72788 for the rest, in the local arm coordinates. One #207 may be reduced to side q≥.89, its opposite and the rest full. For width w∈[W,15.65], anchor each arm's template to its own outer corner (in local coordinates add w−W to both components). The physical two-gauge arm is inside these displacement and angle tubes, but its reduced #207 is below the .89 size condition.

Write (s,c)=(sin .72788,cos .72788), b=(s,c), A=(s+c)/√2, e=(c−s)/√2. Then b·p=A u−e v. The receipt and script contain the actual templates and verify the rounded support guards using decimal fractions and Taylor bounds.

1. #221 → #141 is necessarily nearly vertical; the original transverse separation is <.028. With .18 total drift and .001 bearing allowance, horizontal separation cannot reach 1. Hence y141≤w−1.498, x141≤w−.5. For #141 → #152 the original x and y differences are <1.004 and .722, and the absolute transverse projection relative to b is <.271. Even with .16 combined drift, none of those three rays can meet the required tilted/axis support (>1.205). The remaining ray is within .001 rad of b. Thus b·(p141−p152)>1.203.
2. On the next eight links, the transverse projection starts below .791; adding .16 displacement and .0015 projection allowance still leaves it below 1. The last link has more movement but starts below .227 and needs at least .945 even with q=.89. Signs cannot reverse. Every link costs at least its mean side minus .0015 in b projection since its distance remains <1.5. Thus eight links consume at least 8−.012, less at most .055 on the reduced arm.
3. At the two #207 ends, each v starts in (.760,.764), and their nominal v values coincide by reflection. Each stays below .89 and the absolute difference is at most .25. Their u order cannot reverse (both nominal local u>11.492). Adding the two chain costs and subtracting the box diagonal gives the maximum physical u separation:

       Δu ≤ (15.65−1)·1.414214
             − [2·(.998·.74658+1.203+8−.012)−.055−1.78·.0575]/.99836
          < .971026.

   The upper uses c>.74658, A<.99836, e<.0575. The longitudinal seam rays have transverse component below .06, so their largest projection is <.971026+.25·.06=.986026. The transverse rays are smaller still. The opposing bearings require at least (1+1.1·.89)/2=.9895 on every ray, since their relative cosine-plus-sine exceeds 1.1. Contradiction.

This is a scoped geometric rejection, not a global n229 result. It explains why seeking a slot for #198 alone is insufficient: #207 already fails independently. A future route would have to break the chain or leave its guarded neighborhoods.

## Replay from Co_Kaggle/g9

    python -B -m autoresearch.temp8.dotty_1.astra63_recut229.test autoresearch/temp8/dotty_1/astra63_recut229/replay
    cmp autoresearch/temp8/dotty_1/astra63_recut229/receipt.json autoresearch/temp8/dotty_1/astra63_recut229/replay/receipt.json

Single thread, about 1.5 process CPU seconds. Receipt SHA-256 6774a6b62f36145e4d19234920775dff2fe37198df1baa780f9e0cdd9440e201. No outside poses, board, PR or upload changes.

