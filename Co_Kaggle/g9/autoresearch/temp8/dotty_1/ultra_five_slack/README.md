# Five guarded rectangular modules: squeeze quotas and a hole ledger

Mathematical preflight, not a search of the owned module bank. The
published [Fang note](https://github.com/TheSnakeFang/squarepack-certs/blob/6e26525/note/fang-2026-n2-n-1.md)
gives the motivation and public counts/dimensions only. No external
square coordinates have been read or used.

## Universal necessary test in the nominal-integer class

For each of m≤5 disjoint axis-aligned guarded module footprints take
nominal integer dimensions `a_i,b_i`, a literal unit-square count `n_i`,
and net squeezes `s_ix=a_i−w_i`, `s_iy=b_i−h_i`, where `w_i,h_i`
already include the transport clearance being promised. The intrinsic
defect is `D_i=a_i b_i−n_i≥0`. Set the desired guarded side
`L=k−η` with integer k and `η>0`. The bound below applies when the sum
of positive net squeezes in each axis is strictly less than `1+η`.

1. Choose one true signed x/y separation for every pair. The two
   directional precedence graphs are acyclic. Every weighted
   path fits at guarded side L, so after using the nominal integers
   its dimension sum is <k+1 and therefore ≤k. Earliest integer
   coordinates in the two graphs yield **one nominal integer
   packing of the same modules**. No slicing or symmetry is required.
2. Any completely occupied nominal row has an x-wise precedence
   chain of length exactly k. Such a row must carry total nominal
   width squeeze at least η, or its guarded actual chain is too
   long. Check positive squeeze only for a safe optimistic test.
   Symmetrically, a full column must carry height squeeze at least η.
   Let r and c be the numbers of rows and columns which miss the
   respective quotas. Every such row/column contains a hole.
3. **Endpoint charging** improves the overlap of hole counts to
   `H≥max(r,c,r+c−(m+1),0)`. Follow the r unqualified rows. A hole
   column first seen in one of these rows, apart from the first row
   of the square, must be charged to some rectangle ending immediately
   below it. If the preceding row was unqualified but lacked this
   hole, an occupying rectangle must have ended. If the preceding row
   was qualified, its positive squeeze sum could only drop when a
   rectangle ended. There are at most m such charged rows plus one
   first row. On them, the extra distinct hole columns beyond one
   per charged row cost extra holes. Good rows contribute at most
   their hole count. Hence `c≤(m+1)+(H−r)`. Drop this last term if
   one has no proof of a nominal-integer packing.
4. Sum the count debt: `N≤k²−ΣD_i−H`. A residual hole cannot be
   counted as a new small module unless it is in the admitted
   inventory and all caps are applied to that new inventory.

`slack.py:ceiling` implements a cheap preflight for up to two anonymous
credited modules plus ordinary upright grid blocks, using only
quarter-turn variants and the two ways the special rectangles can
separate. If neither module alone supplies η but they do together,
a qualifying row must lie in the **intersection**, not union, of
their y spans. That intersection is empty if the pair separates in y.
Columns are analogous. It is not a packing generator or a donor
enumeration. Inputs outside the small-total-squeeze premise are not
rejected by this test.

## Useful-size denial with the actual owned scalar frontier

Fang's 17×16 /257 and 22×21 /443 modules have intrinsic defects 15 and
19. Even granting them individually enough guarded squeeze in both
directions, a single such module plus four grid blocks has count cap
`k²−D−max(k−a,k−b,2k−a−b−6)`. At k=23 the two optimistic caps are
507/508 vs S13 510. At k=30 they are **864/870** vs S13 **877**.
There is no S13 win from changing the order of those five blocks.

There is also a no-go with *one arbitrary second advanced module*.
Treat a published rectangular ticket as weak when its **declared**
net squeeze is <η in both axes; our strict comparison uses η=.020.
This concerns a declared guarded box, not an upper bound on the best
possible future squeeze of that ticket or on all packings of its size.
Every full nominal row and column must meet the other credited module
if the weak ticket cannot qualify a line alone. If R is the remaining
waste budget after the first defect (even giving its partner zero
defect), then the partner needs both nominal sides ≥k−R. The modules
cannot separate on either axis if `R<min(a,b)` for the first ticket.
For 511 below 22.98, 17×16/257 leaves R=3 and needs a ≥20×20 partner
whose smaller separating dimension already sums to 36>23.
For 878 below 29.98, the corresponding R=7 and sum≥39>30.
The other documented ticket and the four further examples in Fang's
Section 4 do not rescue these gates. Their wasted-count premiums
`a*b−n+min(a,b)` are all at least 31, while every scanned eligible
owned k≤31 already admits at least `k²−k+1`. No new n is reserved.
An unknown strongly squeezable smaller module or more credited
modules remain outside this particular ticket denial, although
the general quota/holes test still applies where its assumptions hold.

## Exact constructive controls

Five unequal upright rectangles of nominal dimensions 1×3, 4×1,
3×4, 2×2, 1×2 tile side 5. Their overlap graphs of projections are
connected on each axis, so no straight first cut splits the five
rectangles. Exact exhaustive guillotine subset recursion, allowing
quarter turns, needs side **6** for these same rigid envelopes.
Scaling this envelope layout by any integer t gives side 5t against
6t under slicing, with all 25t² physical upright units. It is an
asymmetric axis-aligned *envelope* control, not a tilted grain
windmill. The additional genuinely squeezed control uses five
different 1×4, 5×2, 3×4, 3×2 and d×d boxes with
`d=2+1/√2` and an independently derived 5-square core (four corners
plus a diamond). It has 37 real units at raw side 4+d, <7; the best
guillotine with those same dimensions is exactly 7. The physical
control at guarded evaluator side 6.707152438 is worse than owned
S13 n37 6.598619609. Neither control is a score offer.

The audit checks exact box separation using rational endpoints and
a directed check inside the irrational bracket. It replays the
slicing minima independently without Pareto pruning. The four saved
physical witnesses also pass pinned v20 via all four parsing routes,
with >3.98e−6 actual clearance from every unit to its module's
guarded containing box. No full square-packing fit was run.

From `Co_Kaggle/g9`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_five_slack.slack autoresearch/temp8/dotty_1/ultra_five_slack
python -m autoresearch.temp8.dotty_1.ultra_five_slack.audit autoresearch/temp8/dotty_1/ultra_five_slack
```

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_0813/heterogeneous-rectangles-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `aa50d401a2203388fc384aa1672104026b83b545ee3c0a99ceb3549e501d320d`. The 1-MB primary finite-bank receipt is regenerated rather than stored; its digest is pinned in the compact `outcome.json`.
