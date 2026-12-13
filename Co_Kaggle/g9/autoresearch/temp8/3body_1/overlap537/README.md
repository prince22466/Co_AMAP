# The shared corner costs more than its center

Set W = 23.665. This particular composition fits **534**. Its nominal
536 after dropping both facing end cells still has two overlaps. With
the stated 520 held and additions wholly inside the shared return box,
the upper bound is **535**, not necessarily attained. This is not a
general obstruction for two tilted cores, or for 537.

Use two square windows [0,12.665]² and [11,W]². In each center a
solid 8×8 at 45° with four upright corner stairs T6 (integer inward
cell offsets i,j≥0, i+j<6). These 148 fit because the minimum inward
coordinate sum at the solid is 12.665−8/√2>7. Fill the northwest
[0,11]×[12.665,W] and southeast transpose with 11×11 uprights each.
The nominal inventory before removing collisions is 538.

Number the windows 0 and 1 and take offsets from corners NE of 0
and SW of 1, measuring i horizontally. After omitting (0,0) at both,
each (i,j)=(1,0),(0,1) of 0 overlaps (j,i) of 1 by .665 on each axis.
These are exactly the two conflicts. Instead keep window 0 whole and
omit the full 2×2 corner of 1. This gives 534: the remaining uprights
of 1 clear window 0 in at least one coordinate and its central solid
misses the overlap. Exact signs in (1,1/√2) check all 142,311 pairs
and 2,136 walls of this layout, plus the nominal and held inventories.

Release both facing 3×3 corners completely: 538−18=520 remain.
The prescribed return box [9.665,14]² contains all released cells.
Its northwest and southeast corners of side 1.335 are filled solid
by retained uprights. Remaining area is at most
4.335²−2·1.335² = 15.227775, allowing at most 15 units of any angle.
In particular even 536 needs a change outside this exchange.

S13 spans are 23.596043116631794 at 534 and 23.687041564792597
at 537. Neither was improved. No source positions, fit or score.

    sha256sum -c checksums.txt
    python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json
