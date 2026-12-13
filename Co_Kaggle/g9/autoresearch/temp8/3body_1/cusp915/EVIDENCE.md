# Replay the saved n915 aligned-component contrast

`evidence.tgz` restores the unmodified `out` directory. SHA-256 `df63149b9528cbc3322ee0ca0445b687564fe8d07938165dfb2671d3119e3d3e`. In a clean checkout extract `../strip915/evidence.tgz` in `../strip915` too, for matched-control records and the reader adapter.

```sh
tar -xzf evidence.tgz
sha256sum -c checksums.txt
RECHECK=1 sh run.sh audit out /path/to/source-dir /path/to/g9 | cmp - audit.json
```

As for [the initial pilot](../strip915/EVIDENCE.md), the source directory must hold the original `submission_13.csv` as `s13.csv`, and the g9 path provides the pinned evaluator. This audit performs no new LPs.
