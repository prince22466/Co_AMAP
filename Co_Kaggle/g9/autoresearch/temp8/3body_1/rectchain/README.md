# Rectangular diagonal assembly with just one spacer per junction

**A constructive improvement over wrapping, not a score gain.** Keep useful modules rectangular. Across two successive modules the unused index can go on **either** axis; it need not be paid twice. True eight-unit examples then give 40 rather than 38 in side 6.942809…, and 87 rather than 85 in side 9.942809…. Both are wider than S13 for the corresponding count. No submission poses were used.

## Allocation

Let m independent modules fit boxes (kᵢ+D) × (lᵢ+D), where 0<D<1 and kᵢ,lᵢ are positive integers. Count kᵢlᵢ+rᵢ units inside each. The same D may be an upper bound on the two fractions. Choose their orientations (including transposes) and order. Write X=Σkᵢ, Y=Σlᵢ. Then a square of side K+D holds **K²+Σrᵢ** when

    K ≥ max(X, Y, ceil((X+Y+m−1)/2)).

Start the first module at (0,0). After a module starting at (a,b), start the next at (a+kᵢ,b+lᵢ) plus **either** (1,0) **or** (0,1). The budgets K−X and K−Y are nonnegative and total at least m−1; thus assign every spacer. This threshold is exact only for this stepped-index rule with one spacer per junction, not a necessary bound on other embeddings. Boxes are disjoint in their interiors: each pair has an axis with at least 1−D clearance. They all fit inside the host.

For each module reserve the labels [a,u)×[b,v) with u=a+kᵢ, v=b+lᵢ. For every other integer label (i,j) in [0,K)² place an upright square with lower-left corner

* (i+D,j) if for **every** module j<b or i≥u (lower);
* (i,j+D) otherwise (upper).

The lower rule puts the unit below or right of every box. The upper case always satisfies i<a or j≥v for each box. Otherwise there is a module p with j≥bₚ and i<uₚ, and a module q with i≥a_q and j<v_q. If p precedes q then uₚ≤a_q, impossible. If p follows q then bₚ≥v_q, impossible. Equality would mean this label was reserved. Thus the upper unit clears every box too.

Within each class nonidentical labels differ by an integer along at least one axis. A lower label (i,j) overlapping an upper (s,t) would need s≥i and t≤j. But the lower eligibility rule is preserved by increasing i and decreasing j, so (s,t) would itself be lower. There are exactly K²−Σkᵢlᵢ upright fillers. The proof uses whole rectangular enclosures, not assumed empty notches or the original contacts of any unit.

## Exact positive and matched control

Use D=2√2/3, g=1+D/2, in the two-cross construction of `research_astra_construction63/crosscharge/sealed/README.md`. Six axis-aligned centers have x=.5+jg, j=0,1,2 and y=.5 or 1.5+D. Put 45° units at the two cell centers. Their nearest upright centers have L1 distance (g+1+D)/2=1+1/√2, exactly the sum of supports; the two 45° centers are g>√2 apart. This gives eight in (3+D) × (2+D), bonus two. The common pitch cannot simply be tightened: with fractional budget h on both axes one needs 2g≤2+h by width and g≥1+√2−h by diagonal contact for this pattern. Hence h≥D.

Use the untransposed module, then its transpose, then the original, with spacers x then y. For m=2 stop after the first spacer and second module. Costs are K=6,9; filler counts are 24,63. `check.py` uses exact (a+b√2)/6 arithmetic for all 780+3,741 unit pairs, all 160+348 wall tests and all module containments. Contacts are allowed. A version forcing a spacer on **both** axes for these same rectangular copies would require K=6,10 respectively, so the triple specifically exercises the new saving.

For the matched square-wrapping control, first add a row of three upright units to each eight-unit rectangle. The enclosing (3+D) square holds eleven, still bonus two. At K=6,9 the old square rule permits 1,2 modules (4m−1≤K), respectively. Even giving those wrapped units the one-spacer rule permits only 1,2 (3m+floor(m/2)≤K). Filling all other positions gives 38 and 85, not bounds on other ways of using the eight units.

## Why this recipe stops

For m copies the rectangular rule needs K≥3m by the sum of both dimensions. Equality is possible: even with all modules untransposed use a y spacer at every join. At counts 9m²+2m for m=1…10, the saved S13 scalar fractions are **all below .877084**, much less than D=.942809…. In particular n40 is 6.828427124746195 and n87 is 9.838815269948270. For each larger K, that old square seed alone can be framed to K²+2m at the same old fraction. Thus no frame or deletion of these repeated rectangles offers a score gain even before any positive serialization guard. This check is not an exclusion of other rectangular contents or mixed helper inventories.

Replay the two independent formula checks: `python3 -B check.py`. Include the pinned scalar table to verify the comparisons and reproduce the full receipt: `python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`. No external coordinates, fit, v20 run or score claim.
