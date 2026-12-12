# How many 45° units can a full upright grid admit?

**Sharp at the proposed n203 width, but not a new low score.** Set
d=1/√2. In [0,k+d]², k a positive integer, retain k² axis-aligned unit
squares at **arbitrary centers**, and add D unit squares turned 45°
(diamonds of L1 radius d). Interiors must be disjoint; touching is legal.
Then

    5D ≤ 2k+1.

At k=14 this allows only five extras, not seven. A matching construction
below places 201, not 203. This result is independent of any previous
staircase banks, register, n202 layout or finite site selector. No bound
is claimed for missing uprights, other angles or a wider box.

## 1. The occupied grid and the forced gaps

Use generic unit-lattice phases in (d,1) on both axes, avoiding upright
edges. Exactly k² lattice points lie in the box. Every upright contains
exactly one in its interior, so all these markers are used. Label an
upright by its marker row i (bottom to top) and column j (left to right),
both from 1 to k. The k unit x-intervals in each marker row have disjoint
interiors and occur in marker order. Apply the same argument to columns.
Thus its center has the form

    x = j−½ + a[i,j],     y = i−½ + b[i,j],

where 0≤a,b≤d, a is nondecreasing along each row and b along each column.
Every upright therefore contains [j−1+d,j] × [i−1+d,i]. The union of these
guaranteed rectangles is the Cartesian square of the union of k intervals.

A diamond center lies in [d,k]² by the walls. Its L1 distance from those
rectangles must be ≥d: a strict shortfall would also hit their interiors.
In either coordinate the distance to the interval union is at most d/2,
with equality only at an internal gap midpoint. Thus every center is
(q+d/2,p+d/2), 1≤p,q<k. Its four adjacent guaranteed corners are at
distance exactly d. The corresponding upright faces cannot extend any
farther toward the center in either coordinate: even one extension makes
the distance strictly smaller. Consequently the diamond pins

    a[i,q]=0, a[i,q+1]=d for i=p,p+1;
    b[p,j]=0, b[p+1,j]=d for j=q,q+1.

By monotonicity these are complete step profiles. Two diamonds sharing
any such row must have identical q, then share columns and have identical
p, impossible. Similarly for sharing columns. Hence exactly 2D rows and
2D columns are paired, even though no pairing was imposed.

## 2. Binary rounding and a crossing identity

Let H[i,j]=[a[i,j]≥d/2] and V[i,j]=[b[i,j]≥d/2]. Conceptually replacing
a,b by dH,dV preserves **all upright-upright separations**, including
near diagonal contacts. On any separating coordinate two labels cannot
have the same integer index since d<1. When indices differ by ≥2 they
stay separated by at least 2−d>1. With index difference 1, separation
is exactly the weak order of the two offsets (larger index has the
larger or equal offset), preserved by the same nondecreasing threshold.
The four pins survive. No assumption about rounded nonlocal diamond
contacts is needed for the upper bound.

For the algebra only, use H[i,0]=0, H[i,k]=1, V[0,j]=0, V[k,j]=1,
overriding the last column of H and last row of V. These overrides never
enter the crossing sum below or change a pinned jump; each row of H and
column of V now has exactly one 0→1 jump. Let

    Z[i,j] = (H[i,j]−H[i+1,j]) (V[i,j]−V[i,j+1]),  1≤i,j<k.
    J = Σ_{i,j=1…k} (H[i,j]−H[i,j−1]) (V[i,j]−V[i−1,j]).

Each diamond contributes a distinct 1 to J at (p+1,q+1). Write
B[i,j]=V[i,j]−V[i−1,j]. Taking differences first in i then in j,

    Σ Z = Σ_{i=1…k, j=1…k−1} H[i,j] (B[i,j]−B[i,j+1])
        = J − Σ_{i=1…k} B[i,k] = J−1 ≥ D−1.

The first line uses V[0,*] and V[k,*] constant; the second uses the
chosen H endpoints. In particular there are at least D−1 positive terms.

## 3. Each positive term needs one unpaired line

For this step use the **actual rounded bits** for all four neighboring
tiles, not the artificial boundary values. A positive term is of one of
two types:

* Both differences +1: the SW tile has both bits 1. The NE tile needs
  at least one 1, or its two coordinate gaps from SW would both be 1−d.
  Thus row i+1 jumps between j and j+1, or column j+1 jumps between i
  and i+1.
* Both differences −1: the NW tile has H=1 and the SE tile has V=1.
  To avoid the same collision on this other diagonal, SE needs H=1
  or NW needs V=1. Thus row i or column j has the corresponding jump.

Charge one of the indicated jumps. It cannot be on a paired row: that
would pin the identical V profiles in columns j and j+1, contradicting
the nonzero V difference in Z. The transpose rules out paired columns.

A fixed row with a fixed jump after j can pay only at the two neighboring
cells across that row. Paying both would require V[i−1,j]=1 and V[i,j]=0
for that row i, contrary to column monotonicity. Likewise a column j
paying both would need H[i,j−1]=1 and H[i,j]=0 at its jump after i,
contrary to row monotonicity. A row or column without an actual jump
cannot pay. There are therefore at most 2(k−2D) positive terms. Together
with the identity this gives D−1≤2(k−2D), as claimed.

## 4. Exact 201 at k=14

For t=0,…,4 set p=3t+1, q=2t+1. Use one diamond at (q+d/2,p+d/2);
set thresholds r[p]=r[p+1]=q and c[q]=c[q+1]=p. For t<4 set r[p+2]=q+1.
For columns 11 through 14 set c[j]=13. In the center formula of §1 use

    a[i,j] = d [j>r[i]],     b[i,j] = d [i>c[j]].

The walls follow directly. Rows and columns preserve upright order.
Of the two unit-index diagonals, NW–SE is separated in x since r
is nondecreasing, and SW–NE is separated in x since r increases by
at most one per row. Larger index gaps need no contact test.

Every diamond touches its four pins at L1 center distance 1+d. In
a paired row but outside the paired columns the x gap is at least
1.5+d/2>0.5+d, and in a paired column but outside the paired rows the
y gap is as large. Outside both, each component is at least 1.5−d/2,
so the L1 gap is at least 3−d>1+d. Different diamond centers have L1
gap at least 5>2d. The construction is simultaneous.

## Replay

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json

Standard library only. The checker verifies the local 2×2 bit table,
the witness identity, all 804 wall tests and 20,100 pair separations
using doubled distances a+b/√2 with integer coefficients. The general
bound is the argument above, not extrapolated from a finite table.
No coordinate inputs, pose exports, numerical search, parser replay
or submission.
