# Exchange three ranks at 205: five clipped, at least two unrecoverable

**No score gain.** At W=14.814 hold the 109 corner units below. At
most 94 further units with edges parallel to u,v can fit, even with
unrestricted independent translations. This gives a 203 upper bound,
not a witness, and says nothing about other bearings or bank changes.
The separate legal 205 uses a wider side and different ranks.

Use d=1/√2, u=d(x+y−W), v=d(y−x) in [0,W]². Tm is an upright
stair of inward grid cells indexed i,j≥0, i+j<m from a corner.
Ranks are listed SW,NW,SE,NE. Grids below are u,v oriented.

* W=12+4d, ranks (3,11,11,2): 141 + 16×4 centered at (d/2,0)
  =205. This is wider than the S13 n205 scalar 14.8244511461.
* W=14.814, ranks (3,9,10,2): 6+45+55+3=109. Center a nominal
  16×6 at (d/2,d/2). Its widths 16 and 6 clear the two opposing
  pairs of bank support lines, but five cells clip the actual host.
  Drop them: 109+91=200. All 96 returns would be needed for 205.

The exact checker verifies walls and all pairs of both controls.
The initial handwritten total overcounted the narrow ranks by one;
the figures above use their independently enumerated cell counts.

## Six cuts at W=14.814

The NW bank has tips at v=(W−10)d spaced 2d along u, at u=−8d,
−6d,…,8d. At each tip t its rectangle back to that corner occupies
v≥(W−10)d+|u−t| within the host. The walls |u|+|v|≤Wd act like
one more tip at each of ±10d in the outer gaps. A horizontal edge
of length one extending above the tip line by e>0 must therefore fit
between adjacent tips with width 2d−2e; hence e≤d−.5. For SE the
tips are u=−9d,−7d,…,9d at v=−(W−11)d, with walls at ±11d.
Thus each returning square lies wholly within

    −2.905 < −(W−10)d+.5 ≤ v ≤ (W−9)d−.5 < 3.612.

The lines v=−1.920+.999i, i=0…5, cut every return's interior:
both edge gaps and all intermediate gaps are strictly shorter than
one. Each cut through a return contributes length one, without
overlapping any other such open chord. To bound the total free u
length, the SW and NE rectangles back from their respective tips
and the host walls give

    −u ≤ min(Wd−|v|, (W−4)d + dist(v,{−2d,0,2d})),
     u ≤ min(Wd−|v|, (W−3)d + dist(v,{−d,d})).

Summing gives <16.710 on each of the first five cuts and <14.810
on the last. Counting every cut, even repeated tiles, gives at most
5·16+14=94. Exact comparisons use integer signs in Q(√2).

Replay with standard Python 3 and assertions enabled:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
