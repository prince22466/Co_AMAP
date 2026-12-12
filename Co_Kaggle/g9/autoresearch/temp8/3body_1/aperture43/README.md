# Wall slots add two, but seven inserts cannot be paid

**Side W = 6.98 only.** At most 42 units can fit if 36 are upright.
No positions are prescribed for those 36. The proof allows arbitrary
bearings, centers and separating faces for all inserts, including slots
at walls. Thus an actual 43 at this side would need at least eight
nonuprights. We neither exhibit 42 nor rule out a general 43.

The paired synthetic host below has exact capacities **37** without
wall slots and **39** including them. This is not a score gain. Its
39 is wider than S13's scalar 6.810722083068654. No real poses, LP,
fitting, or metric run enter the argument.

## 1. A fixed budget, independent of where the uprights sit

Put k=6, h=.98, W=k+h and ρ=(1−h)/2=.01. Choose a generic translated
unit grid of markers (i+t,j+u), i,j=0,…,5, with t,u in (h,1), avoiding
upright edges. Each upright contains exactly one marker in its interior;
the wall offsets are less than 1. All 36 are occupied, so no additional
upright is possible. Label each owner by (i,j).

Along a common marker row the units' x intervals are in marker order
and have disjoint interiors. Hence the lower-left corners are
(i+a_ij,j+b_ij), 0≤a_ij,b_ij≤h, with a nondecreasing along each row and
b nondecreasing up each column. Every vertical line in the open band
(i+h,i+1) cuts the same six full upright interiors in column i. The
seven free intervals lie within gaps [j,j+h], j=0,…,6, and their
lengths **do not vary across the band**. They sum to h; analogously
for each horizontal band. Total free length budget = 2kh = 11.76.
This full occupancy and the fixed gap lengths are exactly where the
36-upright hypothesis enters. One missing marker invalidates the proof.

## 2. Arbitrary-angle chords remain in their assigned gap

Represent an insert up to reflections by edge direction (c,s), c≥s>0,
c²+s²=1. Write w=c+s, t=w/2 and v=(c−s)/2. A vertical or horizontal
slice at distance D from its center has length

    max(0, min(1/c, (t−D)/(cs))).

Indeed the outer triangular tail runs from D=t to D=v, with edge
slopes of magnitudes s/c and c/s; the middle region has constant
length 1/c. The chord midpoint departs from the center transversely
by at most v: in the central region the absolute shift is (s/c)D,
and each outer tail interpolates linearly to a tip at shift ±v.
Signs and coordinate swaps do not change these bounds.

The center cannot belong to a closed marker band since its central
chord exceeds h (use continuity for a band edge). It lies in a unique
open gap cell (p,p+h) × (q,q+h), with p,q in 0,…,6. Its distance
to either end of each gap is at least t−hcs: at a marker band take a
one-sided limit, since every chord there has length ≤h; at a box wall
use the stronger t. Crucially t−hcs−v=s(1−hc)>0. Thus the midpoint of
any positive vertical chord in a marker band stays in the assigned y
gap q. It can only occupy that column's q-th free interval: crossing
the intervening unit would cause overlap. The horizontal statement
is identical. Even a zero chord bounds the affine expression
(t−D)/(cs) from above; the forbidden central plateau never occurs
on a marker line.

## 3. Charge both sides of each gap

Let m_pq count inserts with cell (p,q) and F_pq be their sum of
1/(cs). For one vertical band i and one free interval q, keep just
the chords from cells (i,q) and (i+1,q). Their affine lower bounds
sum to a function of x with slope F_(i+1,q)−F_(i,q). The fixed interval
length must cover the value at band midpoint i+1−ρ **plus**

    ρ |F_(i+1,q)−F_(i,q)|.

This is the supremum of that affine sum over the open band. A different
endpoint may be used for each free interval because its own length is
constant. No simultaneous alignment of all maxima is being assumed.

For an interior x gap, distances to the two adjacent band midpoints
sum to 1, so that insert's summed midpoint terms are
(2t−1)/(cs)=2/(1+w). For the left or right wall gap, the only adjacent
midpoint is at most 1−ρ−t away, giving at least 2/(1+w)+ρ/(cs).
This extra term supplies the missing variation to a zero outside that
end of the row. Apply the same reasoning in y. Therefore

    2kh ≥ Σ_inserts 4/(1+w) + ρ [TV_rows(F) + TV_columns(F)],

where every row and column of F is padded with a zero at both ends
before summing consecutive absolute differences.

For seven inserts put R=Σ_q max_p m_pq, C=Σ_p max_q m_pq. Since each
integer m_pq is ≤ the product of its row and column maxima, RC≥7 and
R+C≥6. Each padded variation is at least twice its maximum and F≥2m,
so the variation surcharge is ≥4ρ(R+C)≥.24. Yet

    28/(1+√2) + .24 > 11.832 > 11.76.

The midline term alone would not have sufficed. This argument uses
actual chords rather than assuming four diagonal contacts.

## 4. Same-host paired witness

Use phases a_ij=h if i≥P_j and 0 otherwise, b_ij=h if j≥Q_i and
0 otherwise, with P=(1,2,3,3,4,5), Q=(0,0,3,3,6,6). Keep those
36 upright squares unchanged. A vertical marker line in column i now
has only one positive free interval, gap Q_i. Row j has only gap P_j.

Any insert projects to width w>1 on each axis, so some vertical and
some horizontal marker midlines cross its interior. Their pitch is
1, with endpoint margins .99. Only bands adjacent to the center's
gap could be hit, since t≤1/√2<1. Hence q=Q_i for i=p−1 or p,
and p=P_j for j=q−1 or q (in-range indices only). The only possible
cells are (1,0),(3,3),(5,6). Each holds at most one: the margin
t−hcs=(w−h(w²−1))/2 decreases on [1,√2], hence the center region
has side at most 2h−√2 and diameter <1. Two unit incircles cannot fit.

* With wall-gap cells disallowed, use center (3.49,3.49), edge
  (12/13,5/13). This attains 37.
* Allow the wall cells and keep the first insert. Add centers
  (1.49,.70) and (5.49,6.28), edges (4/5,3/5) and (4/5,−3/5).
  This attains 39. The least new-to-upright separating gap is .018.

Run `python3 -B check.py | cmp - receipt.json` for standard-library
rational replay of all 666+741 separating-axis pair checks and 148+156
wall checks, candidate cell incidence and the numerical inequalities
above. Receipt triples list count, zero gaps and minimum gap.

Only a hypothetical complete 43 at this side would earn a guarded
diagonal-envelope gain .01025563516 across distinct 42,43,56,183. In
the previously sealed diagonal_price/check.py use the same S13 scalar
table and 559-module B as main(), then
gain(lookup(B),incremental(B,[module(43,698*T//100)])[2],True).
This is a conditional calculation, not a result for the witness.
