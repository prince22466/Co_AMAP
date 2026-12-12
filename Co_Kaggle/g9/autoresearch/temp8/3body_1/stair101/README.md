# n101 preflight: the repeating interior does not close

No layout, lift or score change. At **W=10.5282**, take the four wall-anchored
upright corner triangles (SW, SE, NW, NE) with ranks (f,b,10−b,g),
1≤b≤5 and independently 0≤f,g≤b. Rank t has upright rows t,t−1,…,1,
including every unit; rank zero is empty. The two opposite main ranks
sum to 10 by design; reversing the box exchanges them. Adjacent ranks sum
to ≤10, so banks are mutually disjoint. This is a chosen family, not a
claim that a competitive packing must use it.

All other units have axes U=cx+sy and V=−sx+cy, with
c=(9+√17)/14, s=(9−√17)/14. Their centers have U=j+p, integer j and
**one common continuous phase** 0≤p<1. They may slide freely in V.
With P=c+s=9/7 and Δ=c−s=√17/7, seven unit staircase steps advance
nine U columns. The finite upper totals for b=1,…,5 are **95,96,96,96,97**.
These are upper bounds, not witnesses. No conclusion for different
corner ranks, notched or moving banks, nonunit column pitches, independent
U phases, different angles, or other widths.

## Why this pitch was promising

Extend just the SE and NW sawteeth indefinitely, removing end walls and
the two terminal banks. At δ=(13−2√17)/9≈.52819875, pair an SE tooth tip
with an NW tip so that their (x,y) difference is (2+δ,−6−δ). This exists
by shifting the two integer indices: tips have forms (i+9−b+δ,i) and
(j,j+b−1+δ), so i−j=b−7. Projected SE minus NW differences are
a=7(√17−4)/9≈.095749 in U and −7 in V. Adjacent tips on each bank
advance by (P,Δ).

A unit centered at U=z clears an NW tip by staying below its V level
minus ½ or moving far enough sideways (exact expressions below).
For any paired tips the central span is at least seven. If the SE index
advances by m>0 relative to its mate, the V span loses mΔ. The two
sideways allowances together are at least
(c/s)·max(0,mP+a−1): moving right of the NW tip or left of the SE tip
has this common slope, and each covers ½ before an allowance starts.
For m=1 this is >1.026>Δ, with larger increments thereafter. Other
index differences do not reduce the span. Thus every lower/upper pair
allows ≥6 for the **center interval**, enough for seven along each U
column in this wall-free model. This does not resolve the ends.

## How the terminal check works

For a tip (x,y), u=cx+sy, v=−sx+cy, h=P/2, define

    A=(cz−x−h)/s, B=(cz−x+h)/s,
    C=(y−h−sz)/c, D=(y+h−sz)/c.

Start with the center interval from the four walls:
[max((h−sz)/c,(cz−W+h)/s), min((W−h−sz)/c,(cz−h)/s)].
Each triangle is the union of rectangles from its outer corner to the
tips (i,t+1−i), i=1,…,t in inward corner coordinates. Separating a
turned unit from each such rectangle gives these necessary restrictions:

* NW: cap V by max(A,C,v−½). SE: floor V by min(B,D,v+½).
* SW: if z<u+½ exclude (A,D). NE: if z>u−½ exclude (C,B).

These are the x, y and relevant rotated-axis separations. Equivalently
extend the rectangles outward to infinite quadrants, which does not
affect collisions inside the box. A separating normal must then have
finite support towards the free side, leaving those three axes.
Touching stays allowed. For each remaining closed interval of length l
allow 1+floor(l) centers independently, even across tiny intervening
gaps. This can only overcount.

The initial floating-point check used enclosing phase bins, not just
midpoint samples. The included replay checks the **same 500 closed
bins** [i/500,(i+1)/500] and 90 rank choices with outward integer bounds.
Phase and W endpoints are exact rationals. A certified 10⁻¹⁴ bracket
around √17 bounds c and s; lower V limits round down, upper limits up,
and forbidden open intervals shrink inward. All j=0,…,13 are included
since 0≤U≤PW<14. The best upper, at four rank-five banks, allows only
37 tilted units plus 60 upright. No center arrays or pose files.

The conditional n101 at W=10.5282 would have saved .00549499 over 11
distinct counts j²+1: 101,122,145,170,197,226,257,290,325,362,401.
Each uses only the pinned binary64 S13 scalar versus j+.5282. Smaller
crops j² or fewer cannot improve since side j already suffices. **No
such 101 was constructed.**

From here: `python check.py ../../.. | cmp - receipt.json` (standard
library; the argument points to the folder containing the scalar table).
