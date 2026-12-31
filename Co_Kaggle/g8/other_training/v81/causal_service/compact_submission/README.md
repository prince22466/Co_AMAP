# V81 Kaggle source-size fix

Kaggle rejected the merged V81 notebook with "The kernel source must be less than 1 megabytes in size." The packaging fix and subsequent dead-code cleanup retain the reviewed V81 active controller and exact numeric parameters, with no new model, heuristic, training, external input or gateway behavior.

* Prior notebook: 2,475,822 bytes (SHA256 eab942f85920933d2afe9fe11704471884586a0afc6349a50ddfff63db8a5d68).
* Compact notebook: **946,963 bytes**, Python source 928,763 bytes; both below 1,000,000 bytes.
* Standard library LZMA + Base85 compresses the reviewed source and model parameters. All active thresholds and terminal predictions retain exact float64 bits, including missing-value routing; only node fields irrelevant to prediction are elided. Threshold dictionary and node masks have reversible numeric representations. No network, pickle, external dataset or additional dependency is introduced. The gateway import and run cell remain visible.
* Uncompressed readable notebook remains available at commit cac741f2dff9f6754fb3486397fb33ae73b8c328. The loader's source and model payload hashes are verified before use. The compressed source equals the cleaned, readable controller produced by the deterministic builder. The old reviewed notebook is retained in Git; the cleanup manifest and explicit source transform are included here.

## Rebuild

From the repository root, using the existing NumPy/SciPy environment:

```bash
git show 'cac741f2dff9f6754fb3486397fb33ae73b8c328:Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb' > /tmp/v81_reviewed.ipynb
python Co_Kaggle/g8/other_training/v81/causal_service/compact_submission/build_compact.py /tmp/v81_reviewed.ipynb
```

The generated notebook and readable cleaned controller.py are written next to the builder. The builder checks source digest, every active model parameter's bits/shape/dtype, compiles both code layers and fails if total notebook size is 980,000 bytes or larger. The readable source can also be inspected by extracting the notebook's compressed source literal and applying Base85 decode followed by LZMA decompress.

## Dead-code cleanup

The production notebook had retained exploratory V82 modes that were disabled by its frozen v83 configuration. Removed those branches, nine unused experimental selector/rollout functions, unused V82 teacher and bias-fit state, the unused portable return-head implementation, unused portions of the return/recovery helper (only the three count-feature exports remain), stale constants, five unused locals, duplicate imports and redundant aliases. Expanded source including decoded helper modules: 13,599 → 12,409 lines (1,190 removed). Main source alone: 11,984 → 11,267 lines.

Native online transition memory and its capacity, user-requested observation/command history, adaptive occupancy inference, room-service projection, opening LP, active controller configuration, fallback/safety logic and optional diagnostic getters remain. Research versions remain in Git. No behavioral change is claimed outside tested parity and regression cases.

## Verification

* 512 boundary/random/NaN rows for each of four predictors: exact raw predictions in native and NumPy paths; isotonic exact.
* Before cleanup, 600 archived Singapore 7 public observation callbacks matched the verified winning controller. The cleanup comparison used separate processes and hashed all normalized continuous and discrete actions over the full 4,109 archived callbacks: identical SHA256, therefore exact command parity.
* 320 callbacks with sklearn unavailable: exact actions.
* 36 synthetic cross-layout callbacks: valid action contract across Atlanta (85 rooms), Denver (36), Phoenix (39).
* All 13 existing safety and occupancy regression tests pass on the final compact notebook.
* Deterministic rebuild produced identical notebook SHA256. Receipts in this directory.
* No fresh physical simulation or Kaggle kernel commit was made. Kaggle acceptance and full leaderboard runtime remain unverified.

Replay scripts are preserved as executed in the research workspace (v81_compact sibling of v81_review and local simulator/archive paths). They require private archived public-observation traces and do not provide evaluator feedback to the actor. The packing builder itself is standalone and uses only the prior notebook.
