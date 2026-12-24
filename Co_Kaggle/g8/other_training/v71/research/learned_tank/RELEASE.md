# Learned tank timing — research-only text release

**The learned controller is not qualified. The original V71 e119 notebook and its action path remain unchanged.** [Start here](START_HERE.md), [full report, model I/O and negative results](README.md), [reproduction](REPRODUCE.md). Both the calibrated primary timing model and final targeted standby alternative failed their storage-relevant admission tests. The independent Denver role was left sealed. The included learned predictor can generate research diagnostics only and cannot issue a tank command.

## Exact published evidence and portability

[Original 85-file research manifest](PACKAGE_MANIFEST.json) records the historical artifact identities. The [transport manifest](TRANSPORT_MANIFEST.json) maps eight large textual aggregate/learned-coefficient JSON/source/notebook files to literal UTF-8 `.partNNN.txt` pieces, and records the original and changed hashes for four path-only source aliases. No trace, per-row observation/action/label, binary archive, or encoded raw data is published. FIT/CAL dataset digests remain in the provenance folder; raw original simulation files remain in authorized local storage. All trained model bytes, selected shadow bundle/notebook bytes, and source numerical implementation stay unchanged. Four source defaults were made portable rather than publishing private internal absolute paths: set `CO_AMAP_REPO`, `V71_REPO`, `V71_CANDIDATE` (optional exact parent override), and `V71_TANK_RESEARCH_LOCAL` (authorized local censor-ablation replay directory) as needed. The published alias files do **not** satisfy the historical original source hashes; fresh relocated collection or replay that requires those source locks must be separately reviewed and re-registered. Do not weaken provenance guards.

To verify and materialize the eight exact canonical text files without overwriting existing files, from the checkout root:

```bash
python Co_Kaggle/g8/rl/v71/research/learned_tank/restore_release.py --unpack
```

This reconstructs literal text byte-for-byte, verifies every original evidence identity or explicitly documented alias, and opens no raw or independent data. Afterwards use the included source/weights to rebuild the shadow notebook using the exact V71 notebook and the commands in [REPRODUCE.md](REPRODUCE.md). No simulator or training is needed for notebook rebuild. The frozen research notebook is `shadow_only/shadow_predictor_test.ipynb` (after restoration), exact SHA-256 `6fae94ed071bff233f8eb466a5a6ce9ba26d539c1aa1b2c7fdc9d71beaadcf7e`, bundle `005e1078060044296c300eb411610a1562fd0f1250e8dbda734ae3febf58fb17`. Verified 24 technical tests, action parity and 20/20 causal feature rows; synthetic fixtures are not a performance result.

The original report's large aggregate diagnostic JSON and learned model files can be inspected as their plain text pieces or reconstructed as described. Exact original data replay requires authorized local evidence and the original source/data/role locks; this publication does not grant data access, release independent data, retrain against calibration, or qualify controller performance.
