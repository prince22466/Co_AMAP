# n=163: mobile staircase-interlocked core pieces

**No score offer.** The most compact actual n163 layout in this experiment is the formula-only scaffold at side **13.363961277958169**, above the **13.0** Submission 13 grid fallback and 12.98 research target. The two moving-module searches did not even beat that scaffold. No imported packing coordinates and no Kaggle submission.

## Coherent paired construction and benchmark

Start from an analytic 9×9 square diamond and four triangular corner stacks of six rows (165 tiles), retaining 163 after two prescribed omissions. Cut the diamond into two connected integer-contact polyominoes along a nonperiodic staircase, allowing actual interlocking teeth and overlapping module bounding boxes. Perturb the two pieces separately, allow independent rigid translations and rotations of all six groups (including the four outer islands), and finally release all tile centers and angles as the box shrinks. The matched straight split uses the same removed cells, pose budgets and compression stages. There is no straight global separator constraint or frozen exterior.

Nontrivial small control: a 4×4 diamond plus four triangular corner stacks, cut along a discrete [3,2,3,1] zipper. The two initial polygons have overlapping center bounding-box area 2.82418 and the perturbed 40-tile seed has maximum SAT violation 0.46605. The matched geometric release restores side **6.8284697651** (vs analytic 6.8284271247), all three v20 routes. This is scaffold recovery, not a discovery of a new n40 packing.

Twelve matched n163 pairs:
- Best verified moving zipper 13.593836314447891, median 13.7076888727.
- Best verified moving straight 13.581655772618856, median 13.6997191394.
- Zipper wins 5/12 pairs. All zipper fits retain at least 78 tilted poses (>0.1°) before exact export, well above the minimum count criterion. Their contact geometry, not absence of tilts, fails to fit the narrow box. No relaxed pose counts qualify unless all unit tiles are exactly verified.

## Scoped fixed-bearing diagnostic

Build cross-piece SAT disjunctions for six independent translations. For each of six selected scaffold instances (three matching pairs), first test every pair of rigid modules with continuous relative translation. Construct the exact-shaped configuration obstacles via Minkowski sums, guarded by deliberately shrinking shapes by 2e−8 and expanding the wall translation bounds so borderline numerical contacts cannot cause a false geometric pruning under ordinary floating precision. For the trials with the two larger opposing rotation amplitudes, the two tilted pieces cannot coexist at **12.98 even without any corner groups**: their continuous guarded relative translation region is empty in all four instances. Pair overlay is floating-point, not formal interval arithmetic. The two remaining (small-angle) six-module MILPs each reached its three-second solver budget without an incumbent. The unresolved cases are **not** infeasibility claims. The fixed-bearing n40 model has an explicitly checked satisfying assignment with width 6.8284272413 including clearance. Model does not rule out changing the shapes, individual bearings, or whole topology.

## Replay

From `Co_Kaggle/g9`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
B=autoresearch/temp8/dotty_1
M=autoresearch.temp8.dotty_1.ultra_163
g++ -O3 -march=native -shared -fPIC "$B/ultra_56/sized.cc" -o "$B/ultra_56/sized.so"
python -m "$M.zipper" --out replay_163_probe --trials 12
python -m "$M.translation" --out replay_163_translation
```

Receipts: `probe/receipt.json` and `translation/receipt.json`. All reported actual packings passed pinned local Kaggle v20 via preserved coordinate text, Python float strings, and default pandas parse-and-save. Bare scaffold CSV SHA256 `828c2819c1f14af13b2f9765d1cc975468652c3bdffa0a9d91f140401ca91914`. None of the CSVs is a Kaggle submission.

