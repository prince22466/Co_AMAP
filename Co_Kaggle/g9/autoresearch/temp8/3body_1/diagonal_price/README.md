# Counting a small square-box breakthrough exactly once

**A conditional multiplier, not a new packing result.** At hypothetical
sides 5.990 for 31 units and 6.990 for 43 units, ordinary framing and
deletion save 0.00802612 over five counts. Combining the modules along a
diagonal brings the estimate to **0.00986499 over eight unique counts**.
Neither assumed root is known here. Existing S13 scalar modules alone
give less than 2.340e−12 from this entire construction. No real layouts
were read, generated, refit or assessed. The only geometry test is a
two-module rational toy.

## Why the count adds

An independently valid square box of side k+h, with k integer and
0<h<1, holds k²+r unit squares. Give this module budget cost k+1,
bonus r, and price h. Choose any nonempty multiset with total cost
≤K+1. Put D=max h. In the host [0,K+D]² reserve a diagonal interval
I={t,...,t+k−1} for each module, starting at t=0 and incrementing t
by k+1 each time. Thus intervals have one unused integer index between
them, the final t+k is ≤K, and each actual subbox starts at (t,t) and
ends at most at (t+k+D,t+k+D). Two distinct subboxes are separated
on both axes by ≥1−D>0.

Start with K² labels (i,j), 0≤i,j<K, omitting each I×I. Put one upright
unit with the following lower left corner on every remaining label:

* i≥j: (i+D,j)
* i<j: (i,j+D).

All endpoints lie in the host, including when indices reach K−1.
Within either class the placements differ by nonzero integer vectors.
For a lower label (i,j) and upper label (u,v), interior overlap in x
requires i≤u (if i≥u+1 the first starts beyond the second), and overlap
in y requires j≥v. But i≥j≥v>u≥i is impossible. A lower label outside
I×I either has j<t, ending below the subbox at y≤t, or i≥t+k, starting
at x≥t+k+D. For upper labels interchange x and y. This applies to
**every** subbox, irrespective of how oblique the units inside it are.

Exactly K²−Σk² fillers plus Σ(k²+r) internal units give K²+Σr, with
no borrowing of gaps, cropping of a module, or orientation assumption on
its contents. Any smaller target count can be obtained by deletion.
This is a sufficient construction, not a bound for unrestricted assembly.
One module recovers ordinary framing and deletion. The cost/bonus rule
is closed under nesting; flattening never increases the cost.

## Exact synthetic control

Use two quincunxes: four axis units in the corners of a box of side
2+h, one unit at its center with unit directions (c,s), (−s,c), where
h=1/(c+s). From the center to any corner-unit center the favorable
diagonal projection is (1+h)(c+s)/2=(1+c+s)/2, exactly the sum of
supports. The central unit's axis width c+s fits. Choose (4/5,3/5)
and (12/13,5/13), so h=5/7 and 13/17. The smaller box really is
smaller; the filler uses the shared larger h.

K=5, intervals {0,1} and {3,4}. Two modules and 17 fillers give 27 at
98/17. The checker uses fractions for all **351 pair tests and 108 wall
tests**, plus each module's own containment checks. Minimum signed
separating gap of the 72 opposite-class filler pairs: 13/17, of the
25 cross-module pairs: 2/7. The receipt gives [pairs, zero-gap pairs,
minimum gap] by type. There are genuine edge contacts and 20 wall
contacts. This arithmetic example is wider than S13's n27 and is not
a submission.

## Exact marginal price

Let B(c,q) be the smallest possible maximum fraction h among lists
costing ≤c with total bonus ≥q. For q≤0 use B=0; if impossible use
B=1, the grid fallback. For q>0 minimize over allowed first modules:

    B(c,q) = min max(h_i, B(c−cost_i, q−bonus_i)).

Costs are positive, so this is acyclic and allows repetitions. No
module has bonus ≥2×cost. Integer budgets ≤32 and demands ≤64 suffice
for every target ≤1000, since K=floor(sqrt(n))≤31. Perfect squares
are already at the area bound. The offer at n=K²+q is K+B(K+1,q).
Budget not used and extra bonus implement ordinary frames and deletion.

For one proposed root of cost d, bonus s, variable fractional side h,
the helper threshold for n is independent of h:

    P_n = min over 1≤m≤floor((K+1)/d) of B(K+1−md, q−ms).
    Savings_n = max(0, B(K+1,q)−max(h,P_n)) / sqrt(n).

Take P=1 for an empty range. B here is the closure of the old 559 S13
scalars. This gives a clipped linear price per target, not a multiple
of the immediate score. For multiple new roots first make their own
table C. Minimize max(C(a,b), B(K+1−a,q−b)) over 0≤a≤K+1 and 0≤b≤q;
every feasible pair of lists admits such a split even if it overfills
the requested bonus. This takes the best offer **once per n**. The
checker verifies the one-root formula against convolution on every
case and rebuilds the joint table independently for the multi-root
scenarios.

### Counterfactual examples, never measured wins

| Assumption | Ordinary counts | Extra diagonal counts | Joint nominal saving |
|---|---|---|---:|
| 30 in 5.990 | 30 | none | .00182574 |
| 31 in 5.990 | 30,31,42 | 133 | .00603194 |
| 43 in 6.990 | 42,43,56 | 183 | .00511251 |
| 31 and 43 as above | 30,31,42,43,56 | 133,157,183 | .00986499 |

30 adds **nothing** once 31 is at the same side; similarly 42 adds
nothing to the pair. Even adding the two separate prices for 31 and
43 is wrong: it pays 42 twice, but misses 157. Two copies of 31 use
budget 12, bonus 12, giving 11²+12=133. The mixed pair uses budget 13,
bonus 13, giving 12²+13=157 at 12.990 against 12.993302611343241.
Two copies of 43 give 13²+14=183 at 13.990 vs 13.999580178736272.
No extra count requires an old helper in this example. At 5.993 and
6.993 instead the eight counts are worth only .00673583 total.

An earlier material-transport n31 attempt at 5.993 reached **6.00017723886**
at best, with both axes locked by different sets of six chords. See
`research_astra_construction/material_ot/sealed/README.md`, SHA256
b30c936644ea72361a3e7e272789d28fc2ded2ba834e87a8d4280d317432da7b.
A prior n43 mixed-angle chain reached only 33 at a 6.98 cap. This
arithmetic does not revive either experiment or assume a successful
repair. The 26 individual sensitivity cases in check.py are selected
n<65 at 0.010 less than their S13 scalar; they are pricing examples,
not feasibility or optimality statements. The extra 0.007 cases use
the same hypothetical reduction for both counts.

## Rounding, clearance, and limitations

Input widths are the **pinned scalar table** in 10⁻¹⁵ units, not
guaranteed exact source enclosures. The old 559-module closure has 52
strictly positive arithmetic differences vs the table, none ≥10⁻⁹ of
side; largest 6.8745e−11. They are not claims of score changes. All
marginals use this slightly stronger closed baseline. The receipt
separates ordinary frames, diagonal combinations of the fresh roots
alone, diagonal with any old helpers, and a guarded sensitivity.
Example: n52's 0.010 reduction suggests 12 nominal gains with helpers,
but only eight survive the guard. Lower/upper score endpoints use
integer square-root brackets at 22 decimals and outward division at
25 decimals per group. These enclose prices on the stated inputs,
not uncertainty in original pose data.

Before any actual use one would need a true common bounding side for
each source, validated on its bytes. Replace each h by a safe upper
value before composing and recompute the budget if it crosses 1.
For an ideal legal arrangement in side S=K+D, scale **centers only**
about the box center by 1+η, using host side (1+η)S. Unit supports on
every separating axis sum to ≥1, so the pair margin grows by ≥η.
Wall margin grows by ≥η/2. If each center's Euclidean transport error
plus its angular vertex error (≤|Δθ|/√2, in radians) is bounded by e
on every parser, pair loss ≤2e and wall loss ≤e. Thus η>2e suffices.
The guarded column prices η=10⁻⁷ (e.g. e≤10⁻¹⁰ would suffice); no such
error bound is assumed measured. The pair example still prices
.0098641453 after this nominal guard. Actual gains require strict
pair/wall checks and the **saved bytes** beating the old side on
decimal, round-trip and default v20 reads, then full-portfolio replay.
No such production test or Kaggle result is asserted.

## Static replay

    sha256sum -c checksums.txt
    python -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json

The standard-library replay reads only the pinned two-column scalar
file. It also checks the rational toy from constants without writing
any coordinates or calling a geometric search.
