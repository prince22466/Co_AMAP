The archive `evidence.tgz` contains the exact `out/` witnesses and checker records.
SHA-256: `f6df2eab74a0e3c8f5eb849db37d348603a865377b2b51f37fe9500a18d23ae9`.
Extract at this directory with `tar -xzf evidence.tgz`, then run `python audit.py out` (Python with NumPy). Use `sha256sum -c checksums.txt` for file integrity. The native experiment runner additionally requires the pinned S13 CSV and shared project modules; static replay does not run an optimizer.
