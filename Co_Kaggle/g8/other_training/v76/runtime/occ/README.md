# V76 occupancy runtime kernel changes

Apply each `patch_source(controller_source)` in order: `patch_occ.py`,
`patch_transition.py`, `patch_sparse.py`. Each takes the control cell's
plain source, returns source, and rejects unexpected/already-patched input.
No artifact weights, features, action rules, limits, numerical precision,
inference schedule, or safety/fallback thresholds are changed.

- **Band marginalization:** to normalize count (k), only coefficient (N-k)
  of the other rooms' polynomial is needed. A valid FP64 correlation computes
  the required contiguous band. No subtraction/FFT and no clipping of tails.
  The endpoint polynomial at the first/last room is exactly the identity.
- **Transition mass:** departure magnitudes have already been computed for
  the truncated Poisson normalizer. Reuse them for negative transitions;
  evaluate positive probabilities only for feasible positive event pairs.
  The diagonal remains the original no-change probability. Aggregate using
  the exact physical signed-count index. The shape-only fallback handles tiny
  instances/nonfinite model internals.
- **Compact signed DP:** trim *only* exact leading/trailing zero coefficients
  from each prefix/suffix polynomial and track the removed left index. Terms
  above (N) cannot contribute to a later nonnegative polynomial product.
  Convolve both directions, read (N-k) adjusting for offsets. Do not infer
  population, prune low probabilities, or relax the aggregate. Failure of any
  normalization/invariant triggers the prior dense implementation, with its
  pre-existing tilted rare-event fallback intact. No persistent DP cache.
- Additional small changes eliminate unused calculations for zero population
  and unnecessary prior initializations. A read-only FP64 table of log-factorials
  through 1024 costs 8,200 bytes; larger inputs retain unlimited original support.
- Convolution and signed summation may have a different floating-point reduction
  order. Algebraic equivalence is **not** a bitwise or hidden-dataset guarantee,
  particularly at decision thresholds. Test actual gateway actions independently.

## Tests

`test_patch_occ.py`: numerical, sequential, history rollover, and optional official organizer gateway with fictional observations.  
`test_transition.py`: direct mass versus old formula, changing/rare headcounts, component comparisons.  
`test_sparse.py`: compact supports, exact infeasible totals, rare-event fallback, aggregate invariant and full transition comparisons.  
`test_combined.py`: all three patches together including large occupied organizer gateway (when `CO_AMAP_REPO` supplied).

Example from repository root (after setting V76_BASE_NOTEBOOK as described in ../FINAL_REPORT.md):

```sh
export OPENBLAS_NUM_THREADS=1
export CO_AMAP_REPO="$PWD"
cd Co_Kaggle/g8/other_training/v76/runtime/occ
python -m unittest -v test_patch_occ test_transition test_sparse test_combined
```

All performance observations in this directory are short CPU **synthetic**
microchecks. The 52-room/52-person fictional organizer gateway produced 10
identical supported decisions, at 150.5 vs. 31.0 ms/call in one run. A 52-room
51→52 synthetic transition measured 74.4 → 20.7 → 17.4 → 10.0 ms after
successive patches. Neither figure is a Kaggle wall-time or score.
