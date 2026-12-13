# n184: simultaneous southwest terminal guards

No gain. At side 14 with 172 retained source roles independently within ±.005 xy/rad, all other centers and angles are free. Twelve arbitrary returns require exactly five below y=4, two in the middle corridor, and five above y=5. The corridor occupies both a west window (2.46<x<3, 4.35≤y<4.75) and an east window (x>3.219, 4.2≤y<5). The west return cannot coexist with any center within .1084 per coordinate of old #8 or .0198 of old #111, irrespective of angle. Keeping a return within .110 of #8 also rules out any near #111 within .040. These are necessary conditions only, not a proof against twelve returns in the unrestricted part of this guarded chart.

Every proposed B relay pin is excluded from that west window by disk separation: the cross/same secant centers must depart their respective .0398/.0504 guards, the upright B by .1004 and the negative-bearing south relay B by .2020. These statements do not assume L or U is held. When all three proposed pins are held within ±.005 xy/rad, independently verified caps for six combined charts are tight at 179 for the two secants and 180 for the four relays. The unchanged real n183 control fits below 13.9999. Each archived control is checked against every pair and wall and all four pinned local v20 readers.

From Co_Kaggle/g9 with GCC, Python and the pinned inputs:

    python -B -m autoresearch.temp8.dotty_1.astra63_cornerbound184.replay /tmp/cornerbound184.json
    cmp autoresearch/temp8/dotty_1/astra63_cornerbound184/receipt.json /tmp/cornerbound184.json

This compiles the integer capacity checker and reads the [companion physical receipts](../astra63_corner184/README.md). Independent portable replay took 7.57 CPU seconds, with a peak of 77,360 KiB per process. Receipt SHA-256 `3deccfc300554ba6c058760607b2a37a030c8e527a0a56247d38ccad85460ead`. No external poses, upload or score change.
