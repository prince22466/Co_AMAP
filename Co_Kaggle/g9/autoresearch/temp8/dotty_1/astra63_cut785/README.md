# n785 → 730: a genuine free cut, but exactly 729 seats

Board 4cf3b97. One width only, W=27.5091626. **Park. No n730 and no score offer.** The extra flexibility changes the geometry substantially but adds no capacity over straight simultaneous cropping. The n730 incumbent is 27.5118391340573894; n729 already has an ordinary 27×27 square.

## Model

Only pinned n785 poses are read. Subtract the physical lower-left corner (−14.346735468726246,−14.203444098931167) from the centers. For original square_id i use code 4i+sx+2sy for adding (−sx,−sy), sx,sy ∈ {0,1}. All four anchors preserve bearings and side 1. An anchor outside the wall by more than 1e−10 is removed. Of 3,140 nodes, 2,914 survive; the smallest rejected wall excess is .05407724.

A pair cannot be chosen if the labels match or if their signed separating-axis gap falls below the specified threshold. For displacement d and bearings a,b this is max |d·v| over both local axes of both squares, minus (1+|cos(a−b)|+|sin(a−b)|)/2. A 1.415 center radius captures every possible clash and all repeated labels. Counts:

| Graph | Gap threshold | Below threshold | Same label | Both | Union |
|---|---:|---:|---:|---:|---:|
| Optimistic | −1e−10 | 10,547 | 4,151 | 1,231 | 13,467 |
| Strict witness search | +2e−14 | 13,732 | 4,151 | 3,541 | 14,342 |

The strict search forbids even touching contacts, to keep just the anchor arithmetic for the literal witness. Maximize the number of selected binary nodes with at most one per maximal clique (8,422 strict cliques by bitset Bron-Kerbosch). No constraint on cut shape, order or cluster membership. The MILP uses presolve off, one thread and a 30-second limit. A solver result is only a way to *find* a witness. The upper bound comes from the independently checked partition, not a solver status, tolerance or time cap.

The control removes a vertical unit strip [u,u+1] and a horizontal unit strip [v,v+1] together; a tile survives if its full projection is on a retained side of both. The shifted pieces beyond each strip translate by −1 on that axis. Screen each break at an upper support or lower support minus 1, with endpoints included and 1e−10 classification tolerance, then check the resulting literal geometry. The best recovered control trims the right and bottom strips: every surviving tile has anchor suffix 2.

## Physical audit

| Arm | Anchor histogram (0/1/2/3) | n | Worst literal v20 side | Worst guarded v20 side |
|---|---|---:|---:|---:|
| Simultaneous straight | 0/0/729/0 | 729 | 27.50916160556519 | 27.50916240084004 |
| Independent labels | 453/89/147/40 | 729 | 27.509161605565247 | 27.509162400840097 |

The free arm genuinely violates order along both axes. #382 moves left even though unshifted #711 starts 7 units farther right; #373 moves down while unshifted #661 starts 20.49914 units higher. Only 677 donor labels are shared (52-for-52 replacement), and 147 identical anchor IDs are shared. Counting geometry rather than labels, 231 of 729 poses coincide to 1e−8.

Each layout passed the full 265,356-pair test plus all walls and label uniqueness. The saved literal.csv files use exact decimal subtraction of the integer shifts and one whole-layout translation into the frame, no other pose changes. Four pinned v20 routes (decimal text, Python repr, pandas default and pandas round-trip) passed for each literal witness; the smallest numerical SAT gap over the routes exceeds 3.7e−14. Separately, a guard multiplies *center separations* by 1+3e−8, centers the bounding box inside W, and preserves each tile's unit size and orientation. Guarded CSVs pass all four routes with SAT clearance >3e−8 and wall clearance >9.9e−8. Guarded geometry is not the reason the raw four-anchor lower witness exists.

## Independent cross-check

The separate astra63_graph785 certificate contains 729 mutually exclusive four-seat classes covering all wall-feasible choices, even with generous guards. With this cap and the literal layouts above, the finite optimum is **729**. The disk certificate needs only the inscribed-disk separation obstruction. See that folder's verify.py for the integer upper-bound replay.

bridge.py independently intersects each of the two lower witnesses with each class of both the SAT and disk partitions. Each arm fills **every** class exactly once, in both certificates. In 250 classes the selected center changes by more than .05, in 52 by more than .1, and in 66 the selected bearing changes by more than .01 radian, via donor replacement rather than rotation. The largest displacement, .50646, replaces anchor 470 with 428 and changes bearing by 23.853°. The structural issue isn't a failure to switch roles. There is no 730th independent seat on these anchors.

## Replay from G9


Extract `n730_donor_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `03092107dea189b85790674bfbad24d769e287b5609632a78f256f0d425b9aff`.

    python -B -m autoresearch.temp8.dotty_1.astra63_cut785.cut autoresearch/temp8/dotty_1/astra63_cut785/replay
    cmp autoresearch/temp8/dotty_1/astra63_cut785/receipt.json autoresearch/temp8/dotty_1/astra63_cut785/replay/receipt.json

Add --solve after the replay directory to repeat the search rather than using selected.json. Here the full solve regenerated the same layout and a byte-identical receipt in 11.82 process CPU seconds on one thread. Other solver versions may select a different optimal layout.

Optional independent joins (point the last argument to the folder containing partition.txt and disk.txt):

    python -B -m autoresearch.temp8.dotty_1.astra63_cut785.bridge autoresearch/temp8/dotty_1/astra63_cut785/receipt.json autoresearch/temp8/dotty_1/astra63_graph785/trial

receipt.json SHA-256 fe7569b09c77a3ab594f5dd03263c934e035f4e897dedc3ad86c0dda00c3e26e. No variable offset sweep or outside poses, no shared board changes, PR or upload.

