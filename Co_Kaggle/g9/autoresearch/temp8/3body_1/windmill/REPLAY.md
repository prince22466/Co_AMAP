# Replay from the repository

From this directory, with Python 3 and no special libraries:

```sh
sha256sum -c checksums.txt
python -B check.py ../inputs/s13_scalar_spans_only.csv | cmp - receipt.json
```

The included scalar table is a score-opportunity screen, not an official v20 parser result; SHA-256 `241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72`. It stores one side per S13 count, with grid fallback where applicable. It contains no packing poses.
