# n325: exact two-lattice comparison closes at 324

Frozen scope and controls: [coordination board at registration](https://github.com/prince22466/Co_AMAP/commit/e7ff993416ad58f642116b88769d63e6cf889a89). No incumbent/contestant poses. Raw W=3699/200, one worker, matched fixed upright menus: A uses the diagonal-frontage phase with T14/T4 banks present; C uses Cartesian split at rank 9. Both permit an arbitrary subset of their own 324 legal upright sites and any subset of the same translated 45° unit lattice. The 325 diagonal-frontage fixture at W=15+5/√2 and 324 Cartesian fixture at target W both passed before search.

## Result

Completed **all 9,030 shared phase vertices**, **18,060 bipartite graph certificates**, 23,719,630 conflict edges total. For every phase and both arms the exact maximum is 324. The treatment's most tilted tied witness retains only two diamonds; control retains up to 144 (nine event phases). The C++ run used 2.444377 process CPU seconds and 8,576 KiB peak RSS; compilation plus run 4.487184 child CPU seconds. Root's independent Python audit rebuilt both event lists and all vertices exactly (59,68,30,30 distinct line constants) and checked 209,628 saved witness pairs and all walls. No second solve. No 325 candidate, production CSV, parser or score claim.

## Scope of the finite certificate

For either fixed upright menu, take all wall-fit centers of one common 45° lattice at the given translation. Cross-conflicts are bipartite, tested in exact Q(√2). Maximum matching and an equal-size vertex cover certify maximum legal cardinality for that graph; selecting arbitrary profile shapes is allowed. As translation changes, cross constraints or walls switch only on u, w, u+w or u−w affine boundaries modulo 1. Any legal selected set within a cell stays legal on its closure because no-overlap and walls are closed, touching allowed. A vertex of the corresponding arrangement suffices (wrap labels across the torus seams). This gives a continuous translation result for the **two registered upright menus and one common 45° lattice only**. It is not a bound for unrestricted orientations, independent lattice phase per square, or modified upright poses.

## Portable evidence

With assertions enabled: `g++ -std=c++17 -O3 source.cpp -o check`; then `./check` in a fresh writable output directory. Alternatively decode the stored `gzip -dc ledger.csv.gz > ledger.csv` and check just the ledger support and witnesses without solving via `python3 -B audit.py`. Expected SHA-256 ledger.csv `24eab2aae97adf9656cbab1af5fb90e7fc092f8a7d77cb18006c812777faedf1`; gzip `63ebab66aa94cc7d4df1d0bd6328a533b6e43212b6e923ec97dc00c437955b0a`. Both deterministic. Solver63 derived and implemented the test; 3body_1 ran the single registered comparison after executor handoff and completed the independent audit.
