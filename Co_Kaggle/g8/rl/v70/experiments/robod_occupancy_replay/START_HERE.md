# ROBOD measured room-count replay: frozen occupancy shadow comparison, no promotion

Three preregistered 72-hour external measured office occupancy windows were mapped into a synthetic simulator geometry. All nine factual stock-V68 histories were completed and the frozen count/hazard models were evaluated once in shadow mode. No model changed control actions; no new model fit, threshold tuning or actual measured HVAC energy/carbon/comfort claim.

| Native-service cohort | Native true/false vacancy admissions | H1/H2 retained true/false |
|---|---:|---:|
| Stock | 722 / 0 | 704 / 0 |
| Raw measured counts | **0 / 0** | **0 / 0** |
| Synthetic one-person presence | 45 / 11 | 41 / 9 |

The raw-count cohort has 1,327 actually vacant and 4,703 occupied room-ticks: native and native-intersection models fail to make useful vacancy proposals. Native precision is undefined when it calls none; it is not safe generalization. Bounded K2/K3 model support is often exceeded. The presence-one arm is a deliberately synthetic dose, not real counts; limited false-admission reductions come with discarded true calls. No frozen model demonstrated robust useful service-cohort generalization. See the [complete report](README.md) for all trained and comparator families, model support, actual untruncated count error, and service-specific metrics.

- [Immutable metadata/source/release provenance](provenance.json), [metric protocol](metric_protocol.md), [release verification](release-verification.json).
- Exact final aggregate JSON compressed SHA-256 `2b06f17fb2c3ac8af38786511eab09a2b3c24b9c86c55730058d12696ccb7420`, original uncompressed SHA-256 `a2238f21df246ffc5dbaf90e699eb5837ed2241c349dc10347d816c8af30145d`. The two large aggregate artifacts are transported losslessly in [parts](aggregate-parts/) and restored along with the other 17 exact original package files.
- [Metadata-only synthetic collection recipe](portable_robod_collection_metadata_only.tar.gz). The generated .npy files encode synthetic floor/zone geometry only. **No raw external room counts, derived labels, time-by-room predictions/features, or simulator trajectories are published.** Source research-use redistribution permission has not been established. Local acquisition recipe is for separately authorized research, not a second release.

To verify without performing any real-data re-evaluation:

```bash
python verify_transport.py
python verify_transport.py --unpack restored-robod-research  # optional exact restoration to a new directory
```

All original 19 payload hashes, five frozen model hashes, nine one-use receipt/config/source pins, derived aggregate summary, five unit tests and the synthetic fixture were independently verified. The exact original evaluator and its metadata are preserved, not modified to obtain a new result. Explicitly do not reuse released windows for model selection/training, rerun the measured-label evaluator, or claim a V70 score gain.
