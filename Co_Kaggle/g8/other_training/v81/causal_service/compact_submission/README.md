# V81 Kaggle source-size fix

Kaggle rejected the merged V81 notebook with "The kernel source must be less than 1 megabytes in size." This packaging-only change keeps the reviewed V81 controller and active numeric parameters, with no new model, heuristic, training, external input or gateway behavior.

* Prior notebook: 2,475,822 bytes (SHA256 eab942f85920933d2afe9fe11704471884586a0afc6349a50ddfff63db8a5d68).
* Compact notebook: **964,778 bytes**, Python source 946,263 bytes; both below 1,000,000 bytes.
* Standard library LZMA + Base85 compresses the reviewed source and model parameters. All active thresholds and terminal predictions retain exact float64 bits, including missing-value routing; only node fields irrelevant to prediction are elided. Threshold dictionary and node masks have reversible numeric representations. No network, pickle, external dataset or additional dependency is introduced. The gateway import and run cell remain visible.
* Uncompressed readable notebook remains available at commit cac741f2dff9f6754fb3486397fb33ae73b8c328. The loader's source and model payload hashes are verified before use. The compressed source equals the reviewed source except relocation of its gateway import and the deterministic numeric model-loading block.

## Rebuild

From the repository root, using the existing NumPy/SciPy environment:

```bash
git show 'cac741f2dff9f6754fb3486397fb33ae73b8c328:Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb' > /tmp/v81_reviewed.ipynb
python Co_Kaggle/g8/other_training/v81/causal_service/compact_submission/build_compact.py /tmp/v81_reviewed.ipynb
```

The generated notebook is written next to the builder. The builder checks source digest, every active model parameter's bits/shape/dtype, compiles both code layers and fails if total notebook size is 980,000 bytes or larger. The readable source can also be inspected by extracting the notebook's compressed source literal and applying Base85 decode followed by LZMA decompress.

## Verification

* 512 boundary/random/NaN rows for each of four predictors: exact raw predictions in native and NumPy paths; isotonic exact.
* 600 archived Singapore 7 public observation callbacks: bit-for-bit same normalized continuous and discrete actions as the verified winning controller.
* 320 callbacks with sklearn unavailable: exact actions.
* 36 synthetic cross-layout callbacks: valid action contract across Atlanta (85 rooms), Denver (36), Phoenix (39).
* Deterministic rebuild produced identical notebook SHA256. Receipts in this directory.
* No fresh physical simulation or Kaggle kernel commit was made. Kaggle acceptance and full leaderboard runtime remain unverified.

Replay scripts are preserved as executed in the research workspace (v81_compact sibling of v81_review and local simulator/archive paths). They require private archived public-observation traces and do not provide evaluator feedback to the actor. The packing builder itself is standalone and uses only the prior notebook.
