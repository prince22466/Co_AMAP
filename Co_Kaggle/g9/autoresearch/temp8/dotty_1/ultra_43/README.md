# n=43: independent polyomino modules and asymmetrically hinged diamond

**No score offer.** Two coordinate-free geometrical constructions were checked at side 6.98, below 7 being required to improve the S13 grid fallback. Neither yielded a legal side below 7.0 at n=42 or 43.

## Independent module atlas

Generate made-from-unit-tile irregular polyominoes (bevel, lug, staircase, L/T/Z modules, clipped diamonds) from integer index sets. Translate and rotate one or two independently, optionally touching a wall. Around them choose axis-tile sites in three phases along each box direction by SAT graph compatibility, permitting interlocking unlike disjoint rectangular module envelopes. The fillers are individual independently selectable poses: there are no row blocks. No Submission 13 geometry was loaded. The analytic 40-tile control, 4×4 diamond plus four triangular corner stacks, was reconstructed by the graph selection and certified at 6.828427241318547 including numerical clearance (all three pinned v20 routes).

- 864 feasible or softened input shapes from 4,096 deterministic Sobol draws plus 91 deterministic center recipes (rejected shapes were not optimized).
- 842 strict candidates reached selection. Final strict coverage: 770 resolved with deterministic clique search at the target count, 72 resolved by a separate numerical ILP with axis clique constraints, zero unresolved or 43-tile completions. Maximum attained count was 40; the cutoff proof is for 43, not optimality of 40. Counts checked only for this **finite** set of centers, walls, angles and axis-bank sites, not the general n=43 geometry problem.
- 0.07 tolerated search overlap produced up to 46 poses; they were reduced to exactly 43 using individual SAT pressure and refit with every pose free. Best was **7.000000280113881**, canonical CSV/Python-float/default-pandas paths all accepted. Only four tiles still tilted >0.1° and the maximum folded tilt was 0.772°, and mean folded tilt was only 0.071°. The necessary mean at side 6.98 is 3.268°, so these angles cannot work at the target, regardless of center locations. Do not treat 46 soft poses as a packing.
- Best 43 fixture `atlas/best_43.csv`, SHA256 `b8390c2e32b5d996a4c84910a55a4ce01f3fcb0bcba2bd927ad3c412f83514c9`.

## Independent global construction

Start from an analytic diamond with independent 2×2 hinges and four unsigned triangular corners. Add one perimeter protrusion to three corners for n43 (or two for n42); the counter-rotated and 15-tile cropped cores supply distinct contact patterns. Compare whole-block motions first, then all poses free, to always-free matched starts (18 starting skeletons × two arms, per size). The best n42 was 7.105232187079052, the best n43 was 7.182376769902814. Both verify on all three paths and beat neither fallback. The n40 control verifies; numerical gradient finite-difference error 1.36e-10. This family cannot justify more annealing from the same scaffold.

## Reproduction

Run from `Co_Kaggle/g9`. The two reusable C++ kernels are in sibling modules.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
B=autoresearch/temp8/dotty_1
D="$B/ultra_43"
M=autoresearch.temp8.dotty_1.ultra_43
g++ -O3 -march=native -shared -fPIC "$B/ultra_exchange/clique.cc" -o "$D/clique.so"
g++ -O3 -march=native -shared -fPIC "$B/ultra_math/orbit.cc" -o "$D/constraint.so"
python -m "$M.atlas" --out replay_43_atlas --sampler 12 --budget 1800
python -m "$M.strict_bound" --out "$D/strict_bound.json"
python -m "$M.strict_covered"
python -m "$M.hinged" --out replay_43_hinged --trials 18
```

Receipts: `atlas/receipt.json`, `strict_bound.json`, `strict_covered.json`, `hinged/receipt.json`. These are local v20 validations, not Kaggle submissions. Do not publish the generated shared libraries.

