# Source manifest

Audit date: 2026-12-06.

| Material | Source | Status |
|---|---|---|
| Overview | https://www.kaggle.com/competitions/squares-in-squares/overview | Indexed text checked |
| Data | https://www.kaggle.com/competitions/squares-in-squares/data | Existing schema and sample endpoints inspected; upstream full text not independently retrieved |
| Rules | https://www.kaggle.com/competitions/squares-in-squares/rules | Full rules not retrieved |
| Metric | https://www.kaggle.com/code/metric/squares-in-squares | Upstream source not retrieved; current version unverified |
| sample_submission.csv | Existing repository file | Header and endpoints inspected; full integrity and upstream identity unverified |

Existing sample Git blob SHA: 5fa3152e78a283463922950681258f38b558a11d. Size: 12872271 bytes.

## Retrieve the official evaluator

```sh
kaggle kernels pull metric/squares-in-squares -p official_source -m
```

Requires Kaggle CLI and any necessary access credentials. Keep the upstream file unchanged, review it before executing, retain its license, record the exact version, retrieval date, dependencies and SHA-256. Indexed sources disagree on metric version; do not assume any particular version is current.

The files official_metric.py and official_metric.ipynb are local scaffolds, NOT copies of Kaggle's metric. No official scoring parity is claimed. The loader expects a reviewed source with a score callable; notebook-specific setup may require adaptation.

## Validation gate

Run `python -m unittest metric_validation_tests.py` from this directory. Tests have not been executed against the repository CSV during this audit. Before optimization acceptance, run the pinned upstream metric against the full grid, partial submissions, rotated near-contact cases, malformed coordinates, duplicate and missing square IDs, and overlapping configurations. Compare per-puzzle results and aggregate score to Kaggle. Record results here.

No competitor packing or solution code was copied.
