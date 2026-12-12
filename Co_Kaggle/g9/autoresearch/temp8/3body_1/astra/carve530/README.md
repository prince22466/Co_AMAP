# Reverse frame at n530: one tile short even with four independent shifts per tile

**No score offer.** With Submission 13's 577-square donor, all three arms retained exactly **529 of 530** needed squares at every tested overlap allowance. No refit was unlocked. No target coordinates, other donor, public layout, submission or alternative count search was used.

## Frozen experiment

The board registration was `6c9de804`. Only the scalar 23.525338814630194 for n530 was used. The input filter selects the 577 group by its second CSV field **before** reading poses. Move the donor's projected lower corner to (0,0); the larger true span minus 1 is **23.518286352542123…**. That is the side T of the fixed, origin-anchored test square. A full valid solution there would be worth about 0.000306 locally, not the full project goal.

Each source tile may be omitted or translated by (0,0), (−1,0), (0,−1), (−1,−1) without changing angle. At most one copy per source ID. Wall error at most 10⁻⁸. Use the largest separating-axis gap over the two edge normals of each square, with both signs; its negative is the tested penetration. An allowed penetration is a **search tolerance, not permission to submit overlapping squares**.

* Straight: one projection cut per axis; split the tolerated penetration between the two sides. Enumerate interval endpoints.
* Sequential: optimize a single shift bit by maximum matching and alternating reachability, then the second bit on the survivors. Try both axis orders and both extremal ties at each step, eight outcomes per threshold.
* Joint: one placement vertex per wall-valid phase and source ID. Same-ID or physically incompatible choices conflict. No cut, monotone order, connectedness or shared motion required. Maximal-clique LP bounds with explicit feasible lower bounds suffice here; no branch search needed. Retain the first control witness on count ties. **The reported joint zero-tolerance witness is the straight-cut solution**, not evidence that nonseparable order was used. Both axes have zero order inversions. The upper bound covers all nonseparable assignments, too.

| Allowed penetration | Joint graph edges | Straight | Sequential | Joint count and upper bound |
|---:|---:|---:|---:|---:|
| 10⁻⁸ | 10,238 | 529 | 529 | 529 |
| 0.005 | 9,867 | 529 | 529 | 529 |
| 0.010 | 9,756 | 529 | 529 | 529 |
| 0.015 | 9,686 | 529 | 529 | 529 |
| 0.020 | 9,592 | 529 | 529 | 529 |
| 0.02499 | 9,437 | 529 | 529 | 529 |

The three retained zero-slack diagnostic subsets had no physical conflicts. With 1+3×10⁻⁸ center dilation for serialization, all three had side **23.518287028090712…** on the pinned v20 decimal, pandas round-trip and default routes. These are **529**-tile witnesses only (529 upright already fit side 23). None is a 530 solution. The full-count gate required <0.025 plus either one more legal tile than the controls or ≥25% smaller qualifying threshold. Fully legal direct results would bypass repair. No soft objective, center LP or angle step was invoked. The main pass consumed 4.51 CPU seconds of the 240-second allowance; cover audits consumed under 3 more.

## Verifiable cap, not a global impossibility result

For the most permissive graph the saved [certificate](out/cliques.json) lists 608 cliques. Each list gives a positive integer weight followed by placement numbers `4 × source_id + x_bit + 2 × y_bit`. Recomputing geometric inequalities at 65 decimal digits from the original CSV gave:

1. All 2,114 wall-valid options are covered at least 7 times, weighted. The other 194 exceed the wall by at least 0.00760470519.
2. The certificate uses 3,470 distinct conflicting pairs. Of these, 104 have the same source ID. The minimum penetration across **different** IDs is 0.02503519701275…, strictly above 0.02499.
3. Each selected option spends at least 7 units; each clique can pay for only one selection. Its total budget is 3,703. Thus the exact combinatorial bound is **3,703 / 7 = 529**, including at every smaller threshold. Geometry was checked numerically at high precision, not by formal interval arithmetic.

**Why ID 88 matters only conditionally.** In this cover only three same-ID pairs rely on identity rather than a penetration above 0.02499. Their total incident clique weights are 6 (ID 11; penetration 6.91×10⁻⁶), 4 (ID 27; 1.85×10⁻³⁴) and 7 (ID 88; 2.79×10⁻³³). At 10⁻⁸, ID 11 would still conflict. A 530th selection would need seven extra weight units. Without ID 88's double selection, relaxing the identity rule can add at most four, from ID 27. Hence a 530 in the **hypothetical** repeated-copy model at 10⁻⁸ must use both ID 88 shifts (−1,0) and (−1,−1). Both satisfy the walls, but their infinitesimal positive penetration is not literal geometric touching. This inference is necessary only, and applies before any displacement or angle changes. No repeated-copy test was run.

## Replay

From this directory, with NumPy, SciPy, pandas and mpmath. An optional third argument is the absolute g9 checkout for imports of `autoresearch.common`. The two scripts also use adjacent `research_astra_solver` and `seam` helpers.

```sh
# Audit the frozen certificate (no optimizer calls).
./audit.sh ../../s13.csv out
# To reproduce the registered comparison and original LP-dual extraction:
./run.sh ../../s13.csv /tmp/carve530-replay
./audit.sh ../../s13.csv /tmp/carve530-replay
```

The extraction of integer sevenths uses the observed HiGHS dual (SciPy 1.17.0). If another LP version returns a different dual, audit the frozen `cliques.json` instead. The [audit](out/audit.json) and [full comparison](out/result.json) are separate from the independent geometry of any future packing.
