# Replay from the repository

From this directory:

```sh
sha256sum -c SHA256SUMS
python check.py ../inputs | cmp - receipt.json
```

This only reads the included scalar width table, not full packing data. The 97 bound is for the registered-in-the-receipt bank and common-phase family, not all layouts.
