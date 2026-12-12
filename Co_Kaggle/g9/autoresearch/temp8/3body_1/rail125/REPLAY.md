# Replay from the repository

```sh
sha256sum -c checksums.txt
python -B check.py ../inputs/s13_scalar_spans_only.csv | cmp - receipt.json
```

This checks the scoped arithmetic and nominal price; no fit or scoring parser is run.
