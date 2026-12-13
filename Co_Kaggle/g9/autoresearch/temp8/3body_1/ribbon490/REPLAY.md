# Replay from the repository

```sh
sha256sum -c checksums.txt
python -B check.py ../inputs/s13_scalar_spans_only.csv | cmp - receipt.json
```

This checks symbolic constants and the scoped area bound; it does not run an optimizer or a scoring parser.
