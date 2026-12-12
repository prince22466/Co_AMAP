# Replay from the repository

From this directory:

```sh
sha256sum -c checksums.txt
python -B check.py ../inputs/s13_scalar_spans_only.csv | cmp - receipt.json
```

This checks the static score envelope and the exact synthetic composition, without any production poses.
