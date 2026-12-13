# Do shared wall thresholds pay for a new tile?

**No direct gain of 0.002 in the 959 screened sizes for this family.**
The upper bound allows arbitrary monotone switches but fixes one inclined
bearing tan θ = 1/q (integer q ≥ 2) and requires both sloping end supports
to pass through the full cap widths. It does **not** cover exposed bevels,
truncated supports, differently oriented tails, other slopes, multiple
independent phases or smaller gains. This is not a general bound on
[Bui's construction](https://arxiv.org/html/2508.04603v2#S3). We borrowed
the idea of converting inclined rows to upright column tails from §3,
not any coordinates. No new layout, v20 evaluation or portfolio score.

## Exact family and signs

Write W=k+δ, k=floor(√n), 0<δ<1, t=1/q, P=√(1+t²), S=P−1.
Let fⱼ(x)=u+jP+tx, j=0,…,h. Each of the h nonempty rows between
successive lines has a single train of units inclined by θ. The spacing
P in y is one normal unit. Upright columns are indexed i=0,…,k−1:

- Upper bank uses x in [i,i+1]. Column i replaces the last pᵢ rows and
  stays above fₕ₋ₚᵢ(i+1). Its capacity is floor(A−it+pᵢP), A=W−u−hP−t.
- Lower bank uses [W−i−1,W−i]. It replaces the first bᵢ rows and stays
  below f_bᵢ(W−i−1). Capacity is floor(B−it+bᵢP), B=u+t(W−1).

Both integer sequences lie in [0,h] and are nonincreasing: each row j
loses a left prefix Lⱼ and a right suffix Rⱼ. Put mⱼ=k−Lⱼ−Rⱼ≥1.
A train of z units spans at least z cos θ + sin θ horizontally. It has
width W−Lⱼ−Rⱼ available, hence at most mⱼ+d(mⱼ) units where

    d(m) = floor(δP−t+mS).

The full-support assumption is A,B≥(k−1)t, not a consequence of merely
fitting the tilted squares. Since A+B=W−hP+t(W−2), this forces

    h ≤ H = floor(((q+1)W−2k)/√(q²+1)).

Any additional row-end restrictions only reduce capacity. Cancellation
of Σ(Lⱼ+Rⱼ)=Σ(pᵢ+bᵢ) leaves the upper count

    hk + Σⱼ d(mⱼ) + Σᵢ [floor(A−it+pᵢS)+floor(B−it+bᵢS)].       (1)

Pair column i with k−1−i of the other bank. Their two switch counts
sum to ≤h: otherwise some row loses ≥k+1 positions. The two floor
arguments sum to k−h+C−(h−pᵢ−bₖ₋₁₋ᵢ)S, with C=δ−(1−δ)t<1.
Thus their floors sum to ≤k−h. Set D=d(k). If D≤0 the count is ≤k²;
otherwise it is ≤k²+hD. The infinite tail 2q≥k+1 always has D≤0:
q(δP−t+kS)=qδ−1+(k+δ)(√(q²+1)−q)<q using √(q²+1)−q<1/(2q).
Only 2≤q<(k+1)/2 needs checking.

## Charging the unavoidable fractions

For one bank partition its k terms into successive q-blocks and a
possible final block of length r<q. If a block begins at i, freeze p
at pᵢ. The unperturbed fractional parts of its first m≤q arguments
are m distinct sites at least 1/q apart after sorting, so their sum
is ≥m(m−1)/(2q). Restoring the decreasing p sequence subtracts
S(pᵢ−pᵢ₊ⱼ)≥0 at offset j. A wrap cannot invalidate the lower bound:
{z−v}≥{z}−v for v≥0. Thus the loss in this block is at most
(q−1)S(p_first−p_last). Summed over the bank the drops telescope
to at most h. Put F=floor(k/q)(q−1)/2+r(r−1)/(2q).

Subtracting both banks' minimum fractional sums in (1), using
Σ(pᵢ+bᵢ)=hk−Σmⱼ, gives

    k²+kC−2F+h[2(q−1)S + max_{1≤m≤k}(d(m)−mS)].

Use H times the positive part of the bracket, plus the separate k²+hD
bound above. At n200, q=2, W=14.628569979 this gives **≤198** even
though h=6 and D=1 alone might suggest 200. Independently, 200 at
h=6 would force all six mⱼ≥7 and every paired floor sum to be 8.
Then h−pᵢ−bₖ₋₁₋ᵢ≤floor(C/S)=3, and these 14 nonnegative integers sum
to Σmⱼ≥42, so all are 3. Neither bank may switch past column index 6.
Each first seven therefore has switch count 3, but the paired residue
allowance C−3S<0.09 cannot fit even two consecutive upper-bank
fractional parts, which differ by 1/2.

## The remaining nine gates have D=1

Let r be the largest prefix loss with d(k−r)=1. Let a be the number of
rows with Lⱼ>r and b the number with Rⱼ>r. They cost at least
min(h,a+b) row bonuses: these rows are suffix and prefix, respectively.
The first r upper columns may use h switches in a relaxation, all others
at most a. Let U(a) be the resulting upper-bank floor sum in (1), and
V(b) its lower analogue. The joint contribution after charging the
loss is at most

    max( maxₐ[U(a)−a] + max_b[V(b)−b], U(h)+V(h)−h ).

This follows by writing minus the minimum as a maximum. Retain the
k²+h bound too. For fixed h, as A increases, B decreases and only
upward jumps of some upper-bank floor or the left endpoint can
maximize this bound. Check qA = integer − a(√(q²+1)−q), 0≤a≤h,
including qA=k−1. Exact contacts count; between jumps the bound cannot
increase. No physical search is involved.

## Replay and provenance

Run `python check.py ../../.. | cmp - receipt.json` from this folder
with both pinned scalar input files in that root. For each of S9 and
S13, screen n≤1000 except perfect squares, 2, 3 and the eight excluded
counts listed in the receipt. Each table gives 8,826 finite (n,q) pairs.
Only nine survive the fractional bound; the last test excludes all nine.
The receipt rows give n, q, first cap and event cap. They are separate
upper bounds, not witnesses. The tables differ by over 10⁻⁹ in 33
screened widths, including n367: 19.643196341 vs 19.629232933.

The scalar inputs are the legacy S9 side column of gaps.csv and the
owner's S13 binary64 vertex-span summary (559 accepted groups plus 441
grid fallbacks; its aggregate 22.077132078056966 vs literal-decimal v20
22.077132078057012). No raw poses or alternate parsers are read. Input
hashes are checked. Width is the listed side plus 10⁻¹² for S13 only,
less 0.002√n, rounded **up** to a nanounit. The pad is an operational
margin, not a proof of every binary64 error. The exact exclusions are
at these stated scalar ceilings and all smaller widths in the same bin:
(1) only relaxes as W increases at fixed u. Integer square roots enclose
radicals on a 10⁻¹⁸ grid. Use lower roots when subtracting or dividing
by a positive root, upper when adding, and outward bounds for both
jump arguments. All final floors are integer divisions.
