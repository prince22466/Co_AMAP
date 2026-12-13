# The 8×8 erosion test: a sharp 229 with no split rows

**At W=15.66, the following class has maximum 229.** Start with a
solid 8×8 array of 45° unit squares centered at (7.33,7.33). Retain
any subset whose occupied sites in each array row are one interval
(possibly empty). Place all remaining unit squares upright, anywhere.
Even the original exterior is not fixed. By transposition the result
also holds if each column is an interval. This includes monotone
stair cuts and does not assume symmetry. A 230 in this scheme would
have to split at least one row **and** at least one column, and even
that need not suffice.

This is not a packing bound for another registration, other bearings
or arbitrary 230. The 229 is wider than S13's scalar 15.649818082210203;
the 230 scalar is 15.682926829268308. No score gain, pose input, fit,
or attempted transfer.

## Exact 229 control

Start at width 12.66 with the array centered. In each corner put the
21 upright unit cells at inward integral indices i,j≥0, i+j<6. Their
farthest inward coordinate sum is 7, less than 12.66−4√2, and
adjacent depths total 12. Thus 64+84=148. Add one straight frame at
left and bottom (translating the old contents by (1,1)), then two
at top and right. Each frame from width k+.66 uses k+1 upright
units on one edge and k on the other, omitting the shared corner.
This gives 148+25+27+29=229 with the stated registration. Exact
arithmetic checks 26,106 pairs and 916 wall inequalities.

## Eight translated marker grids

Use generic p,q in (.66,1), and mark (p+i,q+j) over 0≤i,j≤14.
Every upright consumes one marker. Boundary coincidences with any
finite layout may be avoided by an arbitrarily small phase change.
In the following coordinates

    u=x+y−14.66,  v=x−y,  a=p+q−1.66,  b=p−q,

the solid is [−4√2,4√2]² divided into pitches of √2. Markers in
it are (m+a,n+b) with m,n integers of opposite parity; conversely a
point of that form in the solid is a host marker. Indeed m=i+j−13
and n=i−j. Phase freedom is exactly |a|+|b|<.34. Thus each axis sees
exactly integers −5 through 5 in the solid, since 5.34<4√2<5.66.
Their opposite-parity pairs total 60.

For each retained cell charge **one minus the markers inside it**.
The total count is at most 225 plus the sum of those charges. We only
need one phase with integer sum at most four.

Group rows and columns by radial index 0,1,2,3 (from the center), i.e.
the absolute projected coordinate divided by √2 and floored. In order
the radial word is 3,2,1,0,0,1,2,3. First take (a,b)=(±.30,±.01)
with independent signs. Radial even/odd counts for a are

    A = ((1,2),(2,1),(1,1),(1,2)),

and for b they are B=((1,2),(2,0),(2,2),(0,2)). Symmetric sign choices
split each radial count evenly between the two sides in expectation.
Consequently four times the expected charge for one cell at radial
indices i,j is

    D_ij = 4 − A_i.even B_j.odd − A_i.odd B_j.even.

Now choose those four grids with total weight 11/20, and their axis
swaps with 9/20, equiprobably within each quartet. None of the eight
grids has a core-boundary coincidence, so each charge is unchanged
under small generic perturbations. The matrix of **80 times the
expected charge** is

    11D + 9Dᵀ =    0  −9 −13  22
                 −11  40  −4   0
                  −7   4   0   4
                  18   0  −4  40.

For each row of this matrix read the numbers in column order
3,2,1,0,0,1,2,3. The maximum contiguous sums are 22,58,8,108,
respectively (subtract the least earlier prefix). Each row occurs
twice. The expected total is therefore at most
2(22+58+8+108)/80 = 4.9. Some grid has charge ≤4 by integrality.
This proves the claim without enumerating cuts.

## A split cross passes marker counts but fails the physical return

Delete rows 1 and 6 and columns 1 and 6 (zero-based physical order),
i.e. all cells of radial index 2 on **either** axis. This deletes
28 and retains 36, and the interval proof no longer applies.

At least one axis has phase magnitude ≤.17. Its removed strips
(absolute coordinate between 2√2 and 3√2) contain all of ±3 and ±4
after the shift. The other strips contain at least one odd and
one even index: +3 and −4 work for a nonnegative shift, or reflect.
The removed cross therefore covers at least 22+11−4=29 markers:
the first four strips' indices yield 22, and the second axis's
selected odd/even pair gives 11 with four duplicates. Thus mere marker
counts never exclude 230 here.

At a=.30,b=.01 exactly 29 markers were deleted. A putative 230 needs
194 uprights and hence must use every one of the 225−(60−29)=194 free
markers. Consider the free marker (u,v)=(3.30,.01). Any upright owning
it has v contained in [−1.99,2.01] inside (−2√2,2√2). Throughout
this range the retained cells include the two solid slabs
√2≤u≤2√2 and 3√2≤u≤4√2. The marker is between them. The connected
u projection of an upright has length 2, which cannot fit the √2
slit without entering one of the slabs. The strict margins persist
under small generic perturbations. This excludes only the specified
cross, not every split profile.

## Static replay

Run `sha256sum -c checksums.txt` and
`python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`.
Without the scalar argument the same geometric checks run independently.
The standard-library replay verifies the generated control, the parity
counts and cell weights directly from the eight grids, the interval
sums and the slit constants. No optimization or production layout read.
