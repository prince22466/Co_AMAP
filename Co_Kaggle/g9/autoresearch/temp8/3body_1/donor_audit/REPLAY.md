# Replay from the repository

```sh
sha256sum -c checksums.txt
python -B check.py ../inputs/s13_scalar_spans_only.csv | cmp - receipt.json
```

This reconstructs the scoped estimate from the sealed metadata ledger. To regenerate that ledger rather than replay it, the extractor needs the four original research trees.
