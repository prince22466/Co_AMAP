# A continuous doublet corridor reaches 106, not 107

At **W = 10.840**, the following generated family has exact maximum
**106**. This is a hard control at the intended width, not an improvement:
S13's n106 scalar is 10.822908044132856. The n107 reference is
10.846667192843499. No target positions, optimizer, parser run or upload.

## Inventory and witness

Work in [0,W]² and let h=.840, a=2+h, b=1+h. Fix the NW T8 bank
(36 upright cells at inward integral offsets i,j≥0, i+j<8) and the
SE T9 bank (45 analogous cells). At SW keep [0,1]×[0,2] as two upright
units, optionally adding [1,2]×[1,2]. At NE use the reflection
(x,y) ↦ (W−y,W−x) of either SW choice, independently. These are the
**only** upright tiles. All other units have axes

    u=(c,s),  n=(s,−c),  (c,s)=(45,28)/53,  P=c+s, r=c−s.

They can translate independently anywhere, not necessarily in pairs
or even in the same row pattern. Write [t,t+1]×[v,v+1] for their
occupied intervals along u,n. Contact is allowed.

Choose the 2 SW and 3 NE caps. Put ten doublets at j=0,…,9 using
i=0,1,2,2,3,4,5,5,6,7 respectively. In each doublet use

    t = c+2s+j + (.05 for j<6, .18 otherwise),
    v = s(1+i)−c(a+i)+k,  k=0,1.

The phase changes at the seventh doublet. The checker verifies all
5,565 pairs and 424 wall inequalities of the 106 exactly, including
the two boundaries of the stair corridor and contact between doublets.

## No three longitudinal intervals can overlap in their interiors

In the open chamber y≤a+floor(x) and x≤b+floor(y), from the banks
(including trivial continuations beyond their last columns or rows).
Use limits from either side at steps. For a tilted unit its maximum
y−x occurs at (t,v). Denote this vertex by (x,y) in world coordinates
and let z be the fractional part of x. The upper edge going forward
in u has horizontal length c. If z+c≤1, then y+s≤a+floor(x) by a
left limit. Otherwise y+(1−z)s/c≤a+floor(x). Both give y−x≤a−s.

Similarly at (t+1,v+1), the maximum x−y, let z be the fractional part
of that vertex's y. If z≥s, directly x−y≤b−s. If z<s then following
the lower edge backward across the preceding horizontal step gives
x−zc/s≤b+floor(y)−1 by a lower limit. Thus x−y≤b−1+c−s<b−s.
The wall at y=0 creates no exception: the full backward edge fits.
In (t,v) notation,

    −a+s ≤ r t + P v ≤ b−s−2c.

For units with a common interior longitudinal coordinate, their v
spread is strictly less than (a+b−2P+r)/P = 2976/1825 < 2. Three
would require spread at least 2 by separation along n. Thus sorting
by t and taking alternating units gives two chains with disjoint
interval interiors in each chain: otherwise three successive intervals
would share interior. Each chain of m requires

    first t + m + final t' ≤ WP,    where t'=WP−(t+1).

Here t' is the start coordinate in the reflected NE view, with local
(c,s) exchanged. This argument does not assume any original pairings.

## Necessary terminal distances

For either end use local coefficients (C,S)=(c,s) at SW or (s,c)
at NE, local start z and transverse start w. The local minima are
X=Cz+Sw, Y=Sz−C(w+1), so z=C(X+S)+S Y. The leftmost vertex is
(X,Y+C), bottom (X+S,Y), rightmost (X+P,Y+S), top (X+C,Y+P).
The reflected banks have exactly the original descriptions.

Avoiding [0,1]×[0,2] forces at least one of X≥1, Y≥2, z≥C+2S.
For instance extend the box outward to the southwest quadrant ending
at (1,2), harmless inside the walls. The separating normals facing
the unit are the positive Cartesian axes or u, since the transverse
axis has opposite signs.

* **SW, two caps.** Define L=c+2s. If z<L and Y≥2, the left vertex
  has height ≥2+c>a, hence X≥1 by NW. Thus always X≥1 below L.
  Then X+P>b, and to clear the SE rectangle x≥b, y≤1 either Y≥1
  or w+1≤sb−c by the same quadrant argument. The former gives
  z≥c(1+s)+s. The latter uses X≥1 to give z≥A=(1−s(sb−c−1))/c.
  Both L and c(1+s)+s exceed A.
* **NE, two caps.** Let R=s+2c. If z<R and Y≥2, then
  X+s<(R−2c)/s−c+s<1, so the top vertex violates NW. Thus X≥1,
  and the bottom vertex has x≥1+c>b, forcing Y≥1. Therefore
  z≥B=s(1+c)+c. At most one unit has z<R: the z spread is below
  R−B<1, and the w spread is below
  (cR−1)/s−1−(1−sR)/c=1/s−1<1.
* **Three caps, either end.** Necessarily Y≥1. Otherwise the unit
  straddles y=1 (height P>1). Just below the line the open cross
  section lies in [1,b], just above in [2,W]; an interior point
  on the line cannot satisfy both. Thus extend [0,2]×[1,2] to the
  southwest quadrant at (2,2). Below z=2P either X≥2 or Y≥2.
  At SW, X≥2 gives X+P>a, so SE forces Y+ s≥2, giving
  z≥c(2+s)+s(2−s)>2P. The remaining Y≥2 case has X≥1 by NW,
  giving z≥D=c(1+s)+2s. **At most one** SW unit has z<2P:
  the z spread is below 2P−D<1 and the w spread is below
  (2sP−2)/c−1−(1−2cP)/s=1/s−1<1. At NE, X≥2, Y≥1 gives
  z≥s(2+c)+c=D; Y≥2 forces X+s≥1 at the top vertex by NW,
  hence z≥s(1−s+c)+2c>D. In all cases D<2P.

## Counting the final obstruction

If at least 107 fit, discard excess tilted units to leave exactly
107. Minimum costs required for at least one chain are:

| SW/NE caps | Tilted needed | Required t cost | Excess over WP |
|---|---:|---|---:|
| 2/2 | 22 | A+11+R | .0193039832… |
| 2/3 | 21 | A+11+D | .1471074720… |
| 3/2 | 21 | D+11+B | .2495692417… |
| 3/3 | 20 | 2P+10+D | .1783695265… |

For the even cases the alternating chains have equal lengths. At
least one must pay the stronger NE limit R or SW limit 2P because
there is at most one exception. In the odd cases use the longer chain.
Every excess is positive. In particular **1151/59625 is a longitudinal
coordinate deficit, not a required increase in W**. This cap is
only for the stated fixed inventory and single other bearing, not for
alternative cap poses, extra bearings, or unrestricted n107.

## Replay

Run `sha256sum -c checksums.txt` and
`python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`.
Without the scalar argument the same geometric checks run independently.
Only display fields use binary floating point; the continuous arguments
are supplied above, not inferred from sampling.
