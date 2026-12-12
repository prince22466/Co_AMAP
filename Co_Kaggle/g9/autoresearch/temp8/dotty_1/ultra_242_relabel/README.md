# n242: independently mobile, conflict-directed two-source relabeling

**No n241 or n242 improvement.** The 238, 239 and 240 owned source inventories compete in independent flexible slots; n241 is excluded. No old modules are held rigid, no donor crops are concatenated, and no outside poses were used. This is complementary to an all-free n241 birth search.

## Count-first physical gate

Register two donor inventories by finite D4 choices and global offsets inside 15.99995. Give every possible tile label its own continuous axis-aligned x/y shift box (within ±.045, ±.085 or ±.145), clipped to physical walls. Bearings are inherited and fixed, not optimized. Force-conflict edges between the two inventories arise only when **every** true SAT direction is impossible across their relative shift boxes; maximum bipartite independent count is then a necessary upper. Matched initial immobile placement is a separate control. Select 242 labels of low current collision depth in survivors, then solve the complete simultaneous per-tile SAT disjunctions; final true-sized physical parser acceptance, not the relaxed independent-cap or overlap objective, is the gate.

- 477 registrations, 239 below target by forced-conflict count; 238 survive by that necessary condition, up to 252. Maximum fixed-position count 240.
- Sixteen explicit selected layouts of each of 242 and 241: solver certified selected fixed-bearing guarded SAT infeasible for 11/16 and 4/16 respectively; remaining attempts were timeouts, not exclusions.
- Twelve 240-tile grafts physically prove independent mixed-label movement is possible at high density. Best 240 at 15.99994912 is worse than owned S13 n240 at 15.9645935875369. The separated material control also directly revalidates the owned 240.
- Planted 8+8 offset material has static max 8; independent x/y re-labeling physically reaches nine at 3.15999912, via the same two-stage algorithm and exact four parsers.

## Learned geometric no-goods

Taking the convex hull of all allowed relative displacement sectors for a pair relaxes its SAT disjunction, preserving every possible axis choice. Enforce all such inequalities jointly with the independent allowed boxes. When their simultaneous LP is infeasible, minimize the common inequality violation and collect nonnegative dual weights. On the coordinate box, compute the minimum of the weighted linear form by choosing the appropriate endpoints. If this exceeds the weighted right-hand side, **the participating labels alone are infeasible** independent of any other selected sites. Feed the certified small or large label set back as a cardinal no-good constraint.

Thirty such cuts across three focused registrations are captured, including small 3–9-label cuts and larger coherent contact constraints. The separate audit re-derives every active halfspace's support from the exact per-angle relative geometry with extended precision, then recomputes every weighted contradiction. These cuts exclude their own label subsets, not the remaining global count cases. No general n242 impossibility is implied.

## Replay

From Temp 8 scratch with the pinned S13 and v20:

    export PYTHONPATH="$PWD:$PWD/../.." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n242-relabel
    taskset -c 0,1 python -m autoresearch.temp8.dotty_1.ultra_242_relabel.relabel "$R/run"
    taskset -c 0,1 python -m autoresearch.temp8.dotty_1.ultra_242_relabel.learn "$R/run" "$R/learn"
    taskset -c 0,1 python -m autoresearch.temp8.dotty_1.ultra_242_relabel.audit "$R"

Candidate MIP searches are time-bounded, so incumbents may vary. Evidence in run/report.json, learn/report.json, audit.json, and physical CSVs. Dependencies: NumPy, SciPy with HiGHS, pandas, shared SAT/v20 scorer. No upload or outside configuration.

Archived raw results: `../constructive_closure/n242-receipts.tar.gz` (includes both n242 report trees; paths relative to Temp 8).
