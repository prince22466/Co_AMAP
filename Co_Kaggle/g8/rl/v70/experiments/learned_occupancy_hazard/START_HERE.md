# Trained native-conditioned false-vacancy hazard H1/H2: rejected research

**No deployment or controller-score improvement is established.** H1 is a supervised logistic hazard estimator for native vacancy proposals, not a reinforcement-learning controller. H2 is an explicit alias of H1, because all four intended fit-only policy-shift views were exact duplicates (142,848 repeated room-ticks, zero changed actions/activations). The independent three-trajectory native baseline made **0 false vacancy proposals out of 3,980**. At the frozen operational cutoff the model vetoed **300 already-correct proposals**, admitting 3,680. At matched 90% retention every tested method admitted 3,581 correct proposals and 0 false; relative false reduction is undefined without positives and the predeclared 30% gate fails. No new closed-loop trial, fit, score claim, model promotion or changes to V70/rejoin were made.

- [Original detailed methods/results](README.md), [frozen protocol](H1-source/protocol.md), [H1 model](H1/model.json), [H2 alias](H2/model.json), [frozen test aggregate](final-hazard-test.json) and [independent release audit](release-verification.json).
- **Documentation correction:** the original research README's preliminary feature-count sentence says 42+42. The exact final model and pre-fit source have **43 named causal features + 43 validity indicators = 86 coefficients**, including the native-confidence-valid column added before fitting, as recorded in [pre-fit lock](pre_fit_lock.json). The original package and manifest are kept byte-identical; this separate note supplies the authoritative exact count.
- Test data: the immutable one-use seal/release and aggregate outcome are included; no raw sealed labels/feature arrays. Test scenarios are not to be added to training or used for threshold selection.
- Fit/cal: 12 fit trajectories and two independent calibration trajectories. The exact original 14 NPZ/receipt pairs were independently validated against the already-published [predecessor archive chunks](../learned_occupancy/archives/), including the exact previous learned comparator weights. We retain the original archive hashes and do not duplicate data. The H2 text-only portable archive includes the source and four fit-only receipts.

Run offline audits with Python and NumPy from this directory:

```bash
python verify_public_archive.py
python verify_release.py
python -m unittest -v test_hazard test_hazard_veto
```

All four unit tests passed; the frozen H1 shadow notebook rebuilt byte-identically from the pinned V68 notebook with no simulation. [Release verification](release-verification.json) includes the exact digest. To reproduce fit/cal data or the optional static shadow build, follow the original README's commands with the [predecessor restore instructions](../learned_occupancy/START_HERE.md). The optional refit was not run during release validation; it cannot provide a new held-out result.
