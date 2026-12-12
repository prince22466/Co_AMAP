# Replay from the repository

```sh
sha256sum -c checksums.txt
python -B check.py ../inputs/s13_scalar_spans_only.csv | cmp - receipt.json
```

This verifies the exact nominal scalar comparisons in the proof, not a geometric solver or evaluator run.
