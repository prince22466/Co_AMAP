# n107: the borrowed end and the two debts

**Stop: 106 straight, 105 recut.** The extra end square is real, but it costs two positions in the elbow. Neither a legal 107 nor a 106 with a receiving seat was found. All results are physical controls at the n107 material test, not score proposals for any size. No optimizer, outside coordinates, upload, or board change.

From the G9 directory:

    python -B -m autoresearch.temp8.dotty_1.astra63_return107.run

An optional last argument is the output directory. Receipt SHA-256 f8509667e6f141dac60f82b10d4de51bc2496cc853bf7fce18eb1b25a0500d4f; replay about 1.03 process CPU seconds on one thread. Owned n106 only, verified source width 10.822908044132856. Widths: reference n107 10.8466671928434997, material 10.8416671928435, nominal C=10.841661.

## Frozen roles

Owned donor labels are zero-based in the input, pose minima translated to (0,0), angles folded into [−45°,45°). In addition to 84 axial seats, the two positive-bearing populations are 14 at α≈24.671° and 8 at β≈31.956°. The lower end has two axial shoulders and three double rungs (#82,83,86–91); the upper end has only seven occupants (#81,84,85,102–105). The two corner stair banks are invariant as sets under reflection across x+y=C, once #0–35 align to the upper wall and #36–80 to the right. This gives an eight-for-seven terminal opportunity without consuming extra bank width.

The first zone A is those seven upper-end roles. The second zone B comprises #100,101 (the nearest β rung) and #20,77 (opposing upright stair teeth feeding this elbow). In both arms 95 labels are identical, A and B have the same released-label budget of 7+4, and the same finite four-seat rule is used below.

- Straight control: A uses its original seven translated by C−10.822908044132856 in both axes; B must return four. A control placing four is recorded.
- Treatment: mirror the eight low-end poses via (x,y,a)→(C−y,C−x,−a) into A, retaining the originals in place. Assign their images to A in order, then new #106. If the previous B is left unchanged, SAT finds exactly three incompatible pairs: (100,105), (100,106), (101,106), with deficits .78317317, .37165494 and .16706365. These are not a near miss. With all of B released, 95+8=103 is an independently validated host. All four B roles must still be paid for a 107.

## Handoff rule and actual returns

Use the old four B seats whenever clear, plus intersections of supporting lines of nearby fixed obstacles inside [5.4,8.41]×[6.35,8.44]. For each bearing 0, ±α, ±β, −atan(3/7), use both signs on all four SAT axes; each line has offset (1+|cos Δ|+|sin Δ|)/2. Lines beyond a facet endpoint are allowed as generators only. Test every resulting pose against all nearby host squares; the search rectangle is strictly interior to the box. Remove duplicates at eight decimal places and enumerate increasing-index subsets by pair compatibility, relaxing negative pair gaps by 1e−5 in this upper check. The count statements describe **only this fixed vertex list**, not a continuum certificate.

- Straight A: 189 candidate seats, 122 compatible fours, no five. The recorded control rephases the two teeth vertically while retaining the two old β bearings and centers. 102+4=106.
- Recut A: 33 surviving candidates, all upright. There are 230 compatible pairs and zero triples. #20 returns at (5.5169714280,8.341661) touching the mirrored #90 shoulder. #101 is retyped upright at (7.4578200529,6.5029779114), supported to the left by #99 and above by the mirrored #91. #77 and #100 remain unpaid. 103+2=105. The new #106 was counted exactly once.

The validation copies expand center spacings by 1.0000003 and offset by (1e−6,1e−6), never changing square size. Source, 103 host, 106 straight and 105 recut pass all 5,565 / 5,253 / 5,565 / 5,460 physical pair checks, all walls, and pinned decimal, Python, pandas default and pandas round-trip v20 paths. Both final arms occupy side 10.8416639524983; all minimum SAT gaps exceed 2.99e−7 and all wall gaps exceed 1.14e−6.

## A direct pitch check, independent of the vertex list

For the proposed horizontal payment of #101 and #77 between #99 and #76, let both centers have y in [6.45,6.56], x≥7.4 and lie left of #76 (x=W−1.5, y=6.5). Keep #99 nominal and permit each return within ±0.5° of upright. Each independently contains a centered upright proxy h=.99 because .99(1+π/360)<1. For exact uprights h=1.

With c=cos β and s=sin β, let a=(h+c+s)/2. The leftmost center needs x≥x99+a: if its x separation were smaller, y separation is <.317 and the two other possible oblique projections are both strictly below a, as checked in run.py. The rightmost needs x≤W−1.5−(1+h)/2, and the two centers must be at least h apart horizontally. Thus W≥x99+a+h+1.5+(1+h)/2.

This gives 10.95782005 for exact uprights (only .88384095 horizontal pitch is available at C) and 10.93782005 for the relaxed proxies. This excludes the named payment lane, not arbitrary oblique alternatives or another end construction. The wider all-bearing check is a separate sibling experiment.

