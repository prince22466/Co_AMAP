# The two new squares fit separately and together. The 240 upright squares cannot follow.

**Result:** at width **17.585**, two diagonal squares can share one lost upright slot on both centered cross-sections. But the same pair forces at least three losses on shifted sections. Keeping the two n291 panels and this pair therefore permits **at most 238 freely positioned upright units, or 290 total**. This rules out the tested pair, not every pair or all n292 layouts. No upright placement search, competitive layout or submission.

## Actual geometry

Use only the 50 nonupright tiles from S13 n291, centered by the full original bounding box. Let C=17.585/2. Place two literal unit squares at (C−.36,C−.36) and (C+.36,C+.36), each at exactly 45°. This is the diagonal for which the short neighbor-line chords enter the intended edge-aligned windows. Four-axis separating projections certify margins greater than **.0182337649** between the new units, **2.8548441482** to every fixed panel tile, and **7.7253932188** to each wall. Phase shifts below change the inspection lines, never the positions of any tile.

## Same pair, different lines

At transverse phase p, scan the 17 lines p+j, j=0,…,16. Choose any generic shift in p±1e−8; the 17 lines are all and only the unit-period family members in the box. Each upright tile contributes exactly one unit-length chord. No such chord can cross the interior of a fixed occupied interval. Floor each connected free interval length, then sum across lines: this bounds the number of upright squares even when all may move. Horizontal and vertical values agree, but a failure in **either** direction already suffices.

| Phase p | Upright slots, panels alone | Slots after the pair is fixed | Where the slots disappear (line index j) |
|---|---:|---:|---|
| .7925, centered | 241 | **240** | central j=8: 17→16 |
| .600, shifted | 241 | **238** | j=8: 17→15; j=9: 17→16 |
| .730, additional check | 241 | 240 | central j=8: 17→16 |

For both the panels-only and panels-plus-pair columns, independent inner and outer interval enclosures produce the **same integer totals**, so these are exact one-dimensional slot counts throughout the small phase bands. They are not lower bounds on the number of two-dimensional tiles that can fit. At .600, the total 238 suffices to rule out the required 240, with no restriction at all on possible upright centers.

## Why keeping the donor banks is even worse

The pair directly overlaps exactly seven of the donor's 241 upright squares: **30, 65, 137, 138, 147, 282, 290**. Tile 138 blocks both newcomers. Every other upright source square has a certified positive projection gap >.1651262658 to the pair. Keeping those 234 uprights would require recovering **six** upright units. The center-phase complement permits at most **four** replacements; phase .730 permits at most **two** (288 total including the 234 fixed uprights). These are upper bounds, not asserted recovered positions. No omitted bank tile was invisibly counted as material.

## Replay

From this directory, with Python and mpmath:

    PYTHONDONTWRITEBYTECODE=1 python proof.py ../../../s13.csv | cmp - receipt.json

The checker tests source hash and row count, stops coordinate parsing at n291, checks literal SAT signs for all new/old and new/new pairs, and uses 55-decimal interval arithmetic. The occupied intervals for the hard upper are rounded **inward** to a 1e−10 grid, with all four corners of each entire core-by-phase rectangle explicitly tested inside the material tile. The complementary direction rounds occupancy **outward** to verify the converse one-dimensional slot count when reported. This preserves uncertain or near-integer lengths conservatively. All 17 line counts per arm, axis and phase are saved. Receipt SHA-256: db158670acb768b0c55972141268610861086b0f501acc828e0a7e3c0887362e.
