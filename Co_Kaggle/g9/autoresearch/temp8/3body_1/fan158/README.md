# n158: letting both faces interlock recovers a unit, not a better maximum

**Synthetic result at W=12.970.** Keep one pair of reflected bearings
and 27 independent wall registers per side. In 107 of 729 paired tests,
allowing row ends on both faces to interpenetrate adds exactly one tile
over the best permitted straight cut. In 622 it ties. **Both library
maxima are 143.** Even an axis grid fits 144, an unpaired fan fits 152,
and S13 already fits 155 at this width. No endpoint reaches 158.

| Selected count | 139 | 140 | 141 | 142 | 143 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Straight cut | 3 | 62 | 297 | 270 | 97 |
| Interlocking prefixes | 0 | 43 | 252 | 322 | 112 |

This is a fixed-register finite result, not a bound for untested
phases, freely translated rows, other bearings, other wall locks,
non-prefix subsets or arbitrary packing. No source positions, fit,
parser run or score change.

## Exact library

Center the square at the origin. Put c=60/61, s=11/61, g=c+s,
b=(W−g)/2. Tile centers must be in [−b,b]². The long row direction
is (c,s); 13 tiles in a row have horizontal extent 13c+s=791/61<W.
Each left fan uses all lines

    v = cy−sx = r+phase,  r integer, |v| ≤ b g.

The 27 phases are 0 and ±(b g−j cs) modulo 1 for j=0,…,12,
all exact multiples of 1/744200. These are single-row capacity events,
not all cross-contact events. Place the first center on the leftmost
permitted point (on x=−b or y=−b), then step by (c,s) until the
next center would violate a wall. Neighboring lines are one apart, so
each fan alone is legal. The right fan is reflected in x=0 and may
choose its own phase. Both use integer coordinates scaled by
D=660·744200; all rational contact tests retain equalities.

Freeze all left tiles wholly in x≤−W/4 and right tiles wholly in
x≥W/4. The straight control optimizes a cut z with |z|≤W/4. It keeps
all left tiles with x+g/2≤z and right tiles with x−g/2≥z. Only the
lower z endpoint and left entry events need checking: between entries
the right count cannot increase. This also guarantees a legal prefix
choice for every pair of registers.

## Exchanging tips and certifying the optimum

Let each row keep an independent prefix of any length respecting the
locks. Use a bipartite graph of the left and right sites. The exact
overlap condition for opposite bearings, using unscaled absolute center
differences X,Y, is

    61·max(60X+11Y,11X+60Y) < 4260.

Indeed the maximum over the four local axes is the max expression
divided by 61, and each required support sum is cg=4260/3721.
A horizontal gap ≥g can be skipped. Touching is allowed.

In a source/sink cut keep left sites on the source side and right sites
on the sink side. Charge one to drop a left site by a source-to-left
edge, and one to drop a right site by a right-to-sink edge. Use capacity
10,000 instead for locked sites and for the following implications:

* left conflict site → right conflict site;
* left successor → left predecessor;
* right predecessor → right successor.

These implement all pair exclusions and both directions of prefix
ordering. Since a protected straight cut always exists and all site
counts together are below 10,000, no such edge need be cut. The
verifier checks capacity, flow conservation and equality of the integer
flow and cut, then independently tests locks, prefixes, all cross
conflicts and the retained counts. The resulting cut is an upper
certificate on the retained count as well as a witness, for this graph.

## A matched +1, with every displaced tile counted

The first pair attaining the best count and then largest paired gain
has phases 96193/744200 and 143993/744200. Each fan has 151 sites.
There are 807 cross conflicts; 302−159=143 sites survive the minimum
cut. The held cut at x=258087/134200 keeps 94 left and 48 right.
The new cut extends left rows −6 and −5 by one each, drops one site
on right row −5, and leaves 96+47. Horizontal envelopes then overlap
by 360/671. This is not a packing overlap: direct all-pair projection
tests cover 10,011 held and 10,153 changed pairs. Minimum signed gap
is zero in both, as expected from the exact row contacts.

In receipt.json, fans lists phase numerator and size. Matrix entries
give left numerator, right numerator, held count, new count, number
of cross conflicts and certified cut cost. The best field includes
the selected prefix lengths by row and the matched control.

## Replay and correction note

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json

Standard library, single thread, internal 58-second CPU stop before
each register pair. The first sanity assertion on row capacity omitted
the horizontal span bound; it halted during fan setup before any cut.
Only that assertion was corrected. For j unit steps the first and last
centers need jc≤2b (hence also js≤2b), and projection of the remaining
center rectangle requires |v|≤b g−j cs. The checked count is therefore
1+min(floor(2b/c),floor((b g−|v|)/(cs))). The generator always used
the actual x and y wall stops, never this assertion to choose sites.
No phase, bearing, wall lock, optimization rule or count changed.
