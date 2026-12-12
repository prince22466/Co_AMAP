# n39: the original missing unit can return, but the wall loses a seat

**No 39.** After a new fully tilted #6 is placed, #34 is present as a full unit. #2 no longer fits. Even freeing all four right-wall seats and #6 simultaneously cannot restore 39 with the other 34 poses held. This is a fixed-host result, not an unrestricted bound for n39.

## One physical bay conversion

Source: the local support39 hard 38 and its label correspondence, not any outside coordinates. The original missing site #34 had a diagnostic gauge of side .98847. This is not a unit and is absent from the control CSV.

Let n=(cos b,sin b), m=(−sin b,cos b), b=37.42524855° from the source lower carrier. The two lower signed supports lacked .0057613 each at the old gauge center. Move that center by .005762(n+m) to restore the full tile. With the original upright #6 in place, the single overlap is #6/#34, by .01615420 vertically.

Rather than squeeze past that stop, convert **#6 itself to the next tilted seat of the lower carrier**, between #29, #34, #3 and #5. Put its top just below #5 and its back face directly in front of #34:

    h = (cos b + sin b)/2
    y6 = y5 − .5 − h − .000002
    x6 = (n·P34 + 1 + .000002 − y6 sin b)/cos b

The resulting center is (5.30861130,4.10478241), at b instead of 0°. #34 is at (4.8022886,3.1209384). The former vertical stop has become a forward tilted face; neither #34 nor #6 has been removed. The only overlap out of the 741 pairs is now #6/#2, by .20396698. Displacing #2 restores a legal 38. The obvious rightmost upright gauge under #1 fits at .79528633, merely a measured placement, not an upper bound.

Both 38s pass all four pinned v20 routes (decimal, Python, pandas default, pandas round-trip) at worst side 6.805720683068656 < 6.805722083068654. All 703 retained pairs and all walls were checked directly. The labels of the held CSV omit #34; the reassigned CSV omits #2. The diagnostic squares are not in the CSVs. No score change or upload.

## Could a different re-tiling rescue #2?

Free **all of #0,1,2,3,6**. The other 34 poses, including the restored #34, are fixed relative to each other. Any five replacement units may have arbitrary positions anywhere and arbitrary bearings. Even a common translation of the host in any box through the incumbent 6.810722083068654 is covered. There are exactly **four** real replacement slots: the changed witness attains four and the following cut excludes five.

Use coordinates attached to the saved host. Its extent in each coordinate starts below .000001 and ends above 6.805. Thus every replacement center is in [.494,6.310724]² and the right wall is no farther than 6.810724. Draw the vertical line x=5.90. A tile at horizontal distance d from that line, with folded angle θ, c=cos θ, s=sin θ and h=(c+s)/2, contributes the nonnegative chord

    max(0, min(1/c, (h−d)/(cs)))

with the upright case taken directly. Disjoint interiors require the sum of all positive interior chord lengths to be at most the box side.

1. **Existing load >2.610.** #11 and #12 each contribute 1. #32 has x>5.49364, h>.700935, cs<.482626, and contributes >.610.
2. **Every new center x≥5.70 contributes ≥1.** If the center is left of the line, d≤.20 < min(h−cs)=1/√2−.5. If to the right, d≤.910724−h and 2h−cs≥√2−.5>.910724. This covers all angles.
3. **At most one new center left of 5.70.** Every pair of units needs center distance ≥1 by their inscribed disks. Integer rectangle subdivision against the protected 34 eliminates everything left of 5.70 except [5,5.70]×[3.54,4.43] (88 boxes excluded, depth 13). There |x−x5|<.5. Any unit whose center is also less than 1 vertically from an upright's center overlaps it: the projections on its own axes are strictly below c+.5s≤.5(1+c+s), and both upright projections are too small. Hence y≤y5−1<4.306. The point (4.805,3.930) lies inside #29; x≤5.10 would put this point inside the candidate's inscribed disk because .295²+.390²<.25. The remaining rectangle has diameter at most √(.6²+.766²)<1.
4. **That exceptional center still contributes ≥.21.** Otherwise x≤5.90−h+.21|cs|. Cover all angles by 1,024 intervals of tan(θ/2) in [−.415,.415]. The unit has a concentric, midpoint-oriented subsquare of side .999189453, since the angular radii are ≤.83/1024 radians and cos r+sin r≤1+r. Midpoint normals come from exact rational circle points. The x limit is relaxed by the angular radius (the Lipschitz bound is .5+.21) plus 1e−8. For each of #5's eight signed SAT choices, maximize its horizontal term over the center interval. A nonnegative vertical coefficient cannot separate the pair. Every negative one yields an upper y bound; take the largest. With that relaxed box, all eight choices against #34 fail. The smallest rejection margin is >.00506. The script uses integer scale 10⁹, exact Taylor bounds on fixed normals and a further 3e−7 downward slack on SAT thresholds. This is continuous angular coverage, not testing 1,024 sample poses.

Thus five additions require **>2.610+4+.21=6.820** along the line, longer than the incumbent. This argument does not require the proposed #6 seat, any order of the replacements, or any of their old supporting faces. The next genuinely distinct construction would have to move or replace a retained support too. No further fitting was done.

## Replay


Extract `n39_close_evidence.tar.xz` and the preceding `n39_evidence.tar.xz` from `autoresearch/temp8/dotty_1` into that same directory from G9. Closing archive SHA-256: `703350badff907a10df3549d072a5d613c597cde466a6896e4a7d550d1922354`.

From G9 with the pinned evaluator:

    python -B -m autoresearch.temp8.dotty_1.astra63_reseat39.reseat autoresearch/temp8/dotty_1/astra63_reseat39/replay
    cmp autoresearch/temp8/dotty_1/astra63_reseat39/receipt.json autoresearch/temp8/dotty_1/astra63_reseat39/replay/receipt.json

The single-threaded geometry, integer proof and pinned verifier use under one process CPU second here. Receipt includes immutable input hashes, both labeled witnesses, the two full-unit clashes and replay data. No external publication, board or submission edits.

