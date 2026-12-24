# Local-only research-use source acquisition recipe

The original data source is [ROBOD](https://github.com/ideas-lab-nus/robod), article DOI [10.1007/s12273-022-0925-9](https://doi.org/10.1007/s12273-022-0925-9). The authors invite research use/citation; dataset redistribution rights were not established. Confirm access/terms for your local private research use first. Never commit or publish original records, derived count panels, replay NPZs or feature trajectories. No source raw/count arrays shipped here.

`fetch_research_source.py` is an optional unexecuted local recipe. It obtains the five exact Git blob objects (not whatever branch is current) through the original GitHub repository's blob endpoint, verifies every Git blob SHA, uses the original audited `audit_source.py` count/time extraction, and checks the aligned private panel's exact SHA256 `3a296aebbb263459c6c3c134c21b573ae87691a9502cce1550f7a53e96bf7a0e`. Alternatively, provide an already-authorized local `Data/` directory, which must have the same five Git blob digests. Source and derived files are local only and must be kept outside the git working copy. This does not start the simulator or evaluate models.

```bash
# Local private research only, after independently verifying access/terms:
python fetch_research_source.py --private-output-root /path/to/private-new-dir --research-use-confirmed
# Or use an existing locally authorized original dataset:
python fetch_research_source.py --local-robod-data-dir /path/to/ROBOD/Data \
    --private-output-root /path/to/private-new-dir --research-use-confirmed
```

The original evaluation's exact external source/geometry/config/count-model/evaluator hashes and case mapping/date/seed plan are in the separate portable manifest/metadata. This recipe creates private data, not a replacement for the one-use release. No model evaluation is performed during reproduction of source metadata or the fictional evaluator tests.
