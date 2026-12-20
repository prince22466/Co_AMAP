# Public DFTHC-SOS reference audit (read-only)

**Not a Submission 16 candidate.** No external circuit or factorization is
claimed as new work or included in the team's candidate. No Kaggle submission
was made. These are comparison points for chemistry-only research.

The untouched FeMoCo verifier in Co_AMAP `ac3a176df6bc33e37370a8de729edaad6e33ae75`
gives Submission 14 cost **3,355,599,588.3155375** at 64 shots per address, so
30× requires a cost of at most **111,853,319.61051792**. This is the DFTHC-SOS
task cost, not the three-task leaderboard's geometric mean.

| Published comparison | Unmodified local cost | Relative to S14 | R/B/C | brot, J | E1/E2 (mHa) | Gap (Ha) |
| --- | ---: | ---: | --- | --- | --- | ---: |
| `8be771c31ca7` | 244,110,047.1322686 | 13.74626× | 9/127/45 | 7, 5 | 19.999999958 / 19.999999958 | 3.9148980000209 |
| `b5a922d802c9` | 321,314,032.1560358 | 10.44336× | 9/130/46 | 8, 5 | 10.24688 / 19.71725 | 3.9169000049696 |

Both rows passed the unchanged official verifier at the full default shots
with the local default salt. The first is extremely close to all three
accuracy/energy limits and should not be read as a robust production point.
The second gives 0.283 mHa E2 and 2.002 mHa gap margins. Neither proves
leaderboard acceptance for an unseen hosted submission.

- [Apache-labeled public artifact dataset, version 309](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits/versions/309).
  `manifest.csv` SHA-256: `d791721e34ee18a405bc15ed8f06be2407dbc68fab2f3f0e2b536a2a5fc6d2cc`.
- First factorization from [varianceofx's Chemistry Assignment Refit, version 1](https://www.kaggle.com/code/varianceofx/qcc-chemistry-assignment-refit).
  The source notebook credits circuit builder Syed Asad Ali and Atakan
  Aldemir's projection compiler. The read-only audit did not execute it.
- Second source: [Leo Tang's VQCC T7421 eligible, version 7](https://www.kaggle.com/code/leotang09/vqcc-t7421-eligible).
- The [competition rules](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/rules)
  separate allowances for public external data from originality and rights
  warranties, and require reproducibility/Apache-2.0 rights for a winning
  submission and its generator. Dataset licensing is not an originality or
  prize-eligibility claim. Both rows are **external research controls only**.

## Reproduce the comparison

For each family ID, download only
`circuits/chemistry/<family>/angle_k_{0..14}.kmb` and
`factorizations/<family>.npz` from the pinned dataset version. Name the latter
`submission.npz` beside the circuits. Compare byte hashes against the JSON
receipt. Use the FCIDUMP and fixed shift from the unmodified official scorer,
checking their expected hashes, not the Git LFS pointer. Run its normal
entry point with no shot/seed/salt overrides:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -m dfthcsos.verify /path/to/chemistry-family
```

Local tools were Python 3.12.16, NumPy 2.5.5, SciPy 1.16.3, kickmix 1.0.0.
All SHA-256 values, source notebook versions and measured resources are in
`prior_work_receipt.json`.

## Independent loss of headroom under naive compression

For the brot=7 public family, even **zero-cost** angle lookups at the same
verified shape/normalization and the optimistic minimum 7 persistent word
qubits would give 6,422 Toffolis × (370 + 7) qubits × 46.86214, or roughly
113.46M. This conditional floor is above the 30× target. It does not bound a
different factorization, numerical accuracy point or rotation precision.

Physical-vector SVD pruning of this family from C=45 to C=44, using the
actual loaded words and fixed integrals, gives E2 21.343 mHa (limit 20 mHa);
a fitted positive scale per group only brings it to 21.271 mHa and raises
E1 to 22.334 mHa. A full nontruncating SVD changes the L1 gauge, increasing
normalization 46.86214 → 61.31678 even when the physical accuracy stays
the same. Don't confuse canonical coordinates with good state-preparation
costs. On Leo's higher-margin family, deleting one rank-one orbital
projector per group and least-squares refitting the retained projectors raises
E2 to 49.51 mHa at B=129 and 96.33 mHa at B=127. Those two compression
sweeps are **word-level diagnostic screens**, not candidate verifier passes.
