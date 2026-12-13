# n106 → n105: a single vacancy cannot release six independent two-tile clamps

**Decision: do not fit the proposed collective, same-support retraction.** S13 n106 is actually **10.822908044132856** on all three pinned v20 routes. The n105 numerical comparator 10.7893037837 would require reducing the side by 0.0336042604. Deleting the conspicuous hinge tile (ID 96) splits the tilted near-contact graph into components of 10 and 11. That does not free either component from the upright banks. Six independent tooth–tile–tile–tooth support chains occur in the intact n106; one deletion leaves at least five. None of those five can retain the same type of support at the target width if the banks stay in their original corner mounts.

**Source scope.** Read only S13 n106, original labels. The two main upright staircase banks carry 36 and 45 units. There are also three near-upright end-cap units and 22 tilted (14 near 24.67°, eight near 31.96°). The near-contact graph used only for diagnosis counts pairs with separating-axis gap <.003 and centers <1.55 apart. The bound below does not depend on that graph threshold.

**Six disjoint original quartets**, in order from NW tooth to SE tooth:

    35 – 86 – 87 – 44
    34 – 88 – 89 – 52
    32 – 90 – 91 – 59
    29 – 94 – 95 – 65
    25 – 96 – 97 – 70
     7 –104 –105 – 79

In each quartet the two bank teeth are exactly upright and the other two tiles have the same literal angle θ. Project along (sin θ, −cos θ). The three consecutive projection gaps on this one signed normal are nonnegative and each below 5e−15 in the *literal source*. These are actual near-tangent common supports, not edges guessed from proximity. All 24 labels are distinct.

**Why no orientation or common translation of an intact rung cures it.** Keep each bank's internal geometry fixed. At side W, move the NW bank inward by (+δ/2,−δ/2) and the SE bank by (−δ/2,+δ/2), δ=W_source−W. This keeps the original adjacent walls flush; it is a specified mount, not the set of all possible bank reshapes. In the ideal tooth lattice write d=W−10. The nearest opposing corners of each quartet's two upright teeth differ by (d,−(1+d)), length √(d²+(1+d)²). The exact decimal-source calculation avoids assuming an ideal grid: all six physical corner distances lie in (1.9556606283,1.9556606284) at the comparator.

For any common unit projection normal, the gap between the projected tooth intervals cannot exceed the Euclidean distance between that pair of physical corners. If two intervening units remain nonoverlapping *in series along that common normal*, their projected widths sum to **at least 2**, even if they independently rotate or slide. Hence the shortage is >0.0443393716 on each surviving common-normal route. The ideal break-even is (19+√7)/2 ≈ 10.8228756555, only 0.000032389 below the observed source. Simply taking out a tile cannot change this shared requirement at five or more disjoint locations.

**Limits.** Real bodies may successfully alternate *different* separating normals at the three interfaces, pass around teeth, swap their roles, or move the banks. This preflight did not realize such a coordinated exchange and does not prove that none exists. The projected deficit is neither an obligatory tile displacement nor a lower bound for all n105 packings. We did not open any n105 geometry, run an optimizer, or submit anything.

**Replay** (from the G9 export root, Python plus mpmath/numpy/scipy/pandas and the pinned v20 evaluator):

    h=research_astra_solver/clamp106
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=local_replay python "$h/replay.py" s13.csv | cmp - "$h/receipt.json"

Package: README.md, replay.py, receipt.json. All core support and corner-distance tests use 65-decimal outward intervals; the near-contact graph is descriptive only.
