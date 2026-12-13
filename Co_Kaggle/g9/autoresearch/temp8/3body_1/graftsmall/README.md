# Trading individual end cells fits 23 in 5.86 × 4.98, not a square win

**One synthetic check.** The 23 true units beat two different 22-unit
constructions and a 20-unit grid in the same rectangle. Both panel searches
use exactly one 45° rectangular panel. The improvement comes from
deleting only the colliding end cells of a corner, rather than reducing
the entire corner by one or more ranks. All contacts allow touching.
No submission coordinates, fit, competition evaluation or score gain.

## Reconstruct the 23

In [0,W] × [0,H], W=5.86, H=4.98, use d=1/√2. Place an a×b=2×4 block
of unit squares, with a-side direction (d,d), b-side (−d,d), centered
at (x,y)=(2.131321,2.282893). The block is tiled edge to edge, so every
internal contact is legal. Its wall halfwidths are 3d.

Number corners 0,1,2,3 in order SW, SE, NE, NW. In each, cell (i,j)
is the upright unit [i−1,i] × [j−1,j] in inward wall coordinates.
Take i,j≥1, i+j≤q. Use q=(3,3,5,2) and delete only NE (1,3) and (1,4).
Thus **8 + 3 + 3 + 8 + 1 = 23**. At the right wall the two deleted
cells conflict respectively with SE (1,2) and (1,1); these two disjoint
pairs already require two deletions. The NE cell (1,4) also conflicts
with SE (1,2). All other pairs are disjoint in their interiors.

The four available corner depths, in that order, are

    x+y−ad,   W−x+y−bd,   W+H−x−y−ad,   H+x−y−bd.

All four meet their q thresholds even with d rounded **up** to .707107.
Thus the entire panel, not just its individual centers, clears the cells.
The 23-unit witness is entry (k,h)=(5,4) of run.json, field best.
Integer xy values there use 8,000,000 ticks per unit. The same check
is applied to both saved constructions of every box.

## What was compared

Use 2 ≤ h ≤ k ≤ 7. Fifteen unequal rectangles have W=k+.86, H=h+.98.
The six control squares have side h+.86. In both panel arms the integers
a,b≥1 satisfy a+b≤9. Across corners independently, choose a rank q from
0 to k+h (skip 1, equivalent to empty), clipped by i≤k and j≤h.

* **Grid:** kh upright units.
* **Whole-corner control:** choose any panel and any admissible ranks,
  but keep *every* cell of each clipped rank. Its rectangle maximum here
  is 22, e.g. a×b=1×5 and ranks (4,0,5,2) at the stored control center.
* **Short-square frame:** the best exchanged layout in side h+.86, plus
  k−h upright columns of h cells each. Here 18 + 4 = 22. This is a fixed
  same-library comparison, not a claim about all smaller square layouts.
  On square entries the field is just the identity and not a comparator.
* **Exchange:** choose the same panel and ranks as in the whole-corner
  search, but retain a largest subset clearing every other retained cell.

In 11 of the 15 unequal boxes exchange beats the best of the other three
controls by exactly one. It ties in four. On side 7.86 it scores 53 units
versus 52 whole-corner; the reported 4×4 panel and opposite rank sum 10
force side ≥ 5+4d, not a new competitive square. None of the counts
asserts optimality outside this library.

## Finite and continuous checks

Write the lower and upper permissible x+y as A=f+ad, B=W+H−r−ad and
those of y−x as D=g−W+bd, E=H−l−bd, for ranks (f,g,r,l). Put t=(a+b)d/2.
After A≤B and D≤E, a center exists exactly when

    max(t,A−(H−t),t−E,(A−E)/2) ≤ min(W−t,B−t,H−t−D,(B−D)/2).

Indeed max(t,A−x,x+D) ≤ y ≤ min(H−t,B−x,x+E), which yields the test by
all pairwise comparisons. The checker uses exact scaled integers at
.707106 < d < .707107. Rounding down relaxes every support requirement;
rounding up tightens them. No half division truncates a noninteger tick.
The coarse opposed-rank and panel wall cuts leave 414,648 cases, of
which 302,770 pass the relaxed test; **all** pass the tightened test too
among those 302,770. Thus no center feasibility decision is unresolved.

Cells of the same corner tile a subset of a grid. Opposite corners are
separated by the full panel support. This leaves a bipartite graph of
actual overlapping cell pairs between SW/NE and SE/NW. A matching of m
disjoint collisions forces ≥m deletions. An alternating-path traversal
constructs a kept set with exactly m deletions; each such set is checked
against all cell pairs. This proves the fixed-rank count without equating
a relaxed upper bound to a feasible witness.

## Why ordinary enclosing frames do not capture this gain

The 23 in 5.86 × 4.98 plus one full row of five needs side 5.98 and gives
28. The same synthetic library already fits 28 in side 5.86. Also, each
saved unequal rectangle has count ≤ kh+h. If two declared rectangles
are stacked in a side K+δ, K integer and 0≤δ<1, both widths ≤K+δ,
the two .98 fractions imply h₁+h₂≤K−1. Adding K−k straight columns
of h upright cells per rectangle and all remaining full rows of K yields
at most (K+1)(h₁+h₂)+K(K−1−h₁−h₂)≤K²−1. This covers that straight
construction, not a shared interlocking seam or other dimensions.

## Replay

From this directory, standard Python 3, assertions enabled:

    sha256sum -c SHA256SUMS
    python check.py | cmp - run.json

The checker only enumerates these synthetic modules. No external files
or nonstandard packages are required.
