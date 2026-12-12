# Two tilted inserts fit; a third forces an upright collision

**At W = 6 + h, h = 157/200 = .785**, the maximum count with **36
axis-aligned unit squares** and further unit squares of arbitrary centers
and bearings is **38**. Touching is allowed. No upright position is
prescribed. This says nothing about a 39-packing with fewer upright units.

No competition layout was read, fitted or submitted. The S13 scalar table
lists 6.707106781186553 for 38 and 6.810722083068654 for 39. Those are
reference spans, not a fresh parser or official score. Our actual 38 is
wider, and we did not obtain 39.

## Proof of the upper bound

1. **Register the uprights.** Choose generic t,u in (h,1), avoiding the
   finitely many upright boundaries. Each upright contains exactly one
   point (i+t,j+u), i,j=0,…,5, in its interior. All 36 labels are used.
   In a common row, the uprights intersect the same horizontal line, so
   their ordered left edges are at least 1 apart. Hence the lower-left
   corner of upright (i,j) has the form (i+a,j+b), with 0≤a,b≤h;
   a is nondecreasing along each row and b up each column. The y result
   follows by the same argument on vertical lines.

2. **Locate any extra center.** Every x in (i+h,i+1) cuts the interiors
   of six upright units with full vertical chords. A unit center cannot
   be on that line: its vertical chord is at least 1 but only h remains.
   Equality at a band edge is excluded by continuity of the extra's
   chord near its center. Thus x lies in an open gap (p,p+h), and y
   similarly in (q,q+h), with p,q in 0,…,6.

   Write X=x−p, Y=y−q. If X≥1/2, the cell in the column immediately
   right of the gap is horizontally within h−1/2. That column exists:
   p=6 would give X≤h−1/2 by the wall. Choose the row immediately above
   if Y≥h/2, below otherwise. This row exists by wall clearance too, and
   the same cell is vertically within h/2. Indeed the four adjacent
   cell edges facing a gap have local coordinates between 0 and h, and
   each cell extends a full unit away from its facing edge. The distance
   squared to this upright is at most

       (h−1/2)²+(h/2)² = 7529/32000 < 1/4,

   contradicting the extra's open incircle. Reflecting x and swapping
   axes gives h−1/2<X,Y<1/2. Outer gaps are excluded by wall clearance.
   Two centers in the same gap pair would be less than one unit apart,
   since 2(1−h)²<1. Thus each insertion uses a distinct interior seam.

3. **Pay both diagonal clearances.** In local coordinates each adjacent
   upright's near corner is its phase (a,b). For example the SW cell's
   center is (a−1/2,b−1/2). Its center-to-extra vector has both components
   strictly between 0 and 1, by step 2. The other three vectors obey the
   same bounds after reflection. An upright axis cannot separate: the
   sum of projected radii is at least 1. Nor can an extra axis with
   opposite-sign coefficients in the reflected quadrant: the absolute
   projection of that vector is strictly below 1. This exhausts the
   separating axes except the extra's own normal pointing into that
   quadrant. Axis-parallel extras therefore cannot occur.

   Let (c,s) be the unit normal with c,s>0 in the SW-to-NE direction;
   the other is (−s,c). Along the first normal the SW clearance is
   c(X−a_SW)+s(Y−b_SW)≥1/2, after subtracting the upright support
   (c+s)/2. NE gives the reverse inequality from its own near corner.
   Adding them, and doing the same for the second normal, gives

       c(a_NE−a_SW)+s(b_NE−b_SW) ≥ 1,
       s(a_SE−a_NW)+c(b_NW−b_SE) ≥ 1.

   Each displayed difference is at least r=√(1−h²)>h/2. A nonpositive
   term would leave at most h from the other coordinate, and otherwise
   this follows from Cauchy–Schwarz with the other difference ≤h.
   Thus both left cells have a≤h−r, both right cells a≥r; likewise
   bottom cells have low b and top cells high b. This reasoning allows
   each insertion to choose its own orientation independently.

4. **No third assignment.** Two seams cannot use any common row.
   If they have distinct x gaps, the high a on the first gap's right
   would precede or equal the low a on the next gap's left in that row.
   If their x gaps coincide but the seams differ, apply the same
   argument in a shared column to their distinct y gaps. By symmetry
   neither can they use any common column. Three seams would therefore
   have to match the row pairs (0,1),(2,3),(4,5) to the same three
   column pairs. Among three objects there are three unordered pairs;
   the two consecutive pairs in each order have at least one in common.
   Hence two seams use consecutive row pairs AND consecutive column pairs.
   Their facing upright cells are diagonally adjacent labels. In x the
   left cell has high a and right cell low a, so the distance between
   left edges lies in [1−h,1+h−2r], strictly inside (0,1). The same
   holds for the lower edges in y. The two upright interiors overlap,
   a contradiction.

## Exact 38 witness

Reserve the 2×2 label blocks starting at (0,0) and (3,3). For every
other label use corner (i+h,j) for i≥j, otherwise (i,j+h). In each
reserved block, relative to its start, put upright lower-left corners
at all four combinations of 0 and 1+h. Center the extra at (1+h/2,1+h/2)
with one edge direction (12/13,5/13) in the first block and (4/5,−3/5)
in the second. These are distinct, neither 0° nor 45°.

Run: `python3 -B check.py | cmp - receipt.json`. The standard-library
replay checks all 152 wall inequalities and all 703 pairs by exact
rational projections on both squares' axes. Receipt triples give the
number checked, zero gaps and minimum gap. It also checks the proof's
arithmetic and all six row/column permutations. No search is used.
