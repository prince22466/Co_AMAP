# Replay the saved n915 pilot

`evidence.tgz` contains the unmodified `out/` directory. SHA-256 `848cc3ab52db235722843ec1ad491a340b8bcc77319f935b797da6e5403b4d16`. Work in a fresh directory, or ensure there is no existing `out/` before extracting.

```sh
tar -xzf evidence.tgz
sha256sum -c checksums.txt
RECHECK=1 sh run.sh audit out /path/to/source-dir /path/to/g9 | cmp - audit.json
```

The source directory needs the original `submission_13.csv` under the name `s13.csv`. The g9 directory must have `autoresearch/common/metric_v20.py` beside the byte-pinned `official_v20.ipynb`. Use Python with NumPy, SciPy, pandas and mpmath. The included replay adapter is the original reader's `verify` and `group` functions without unrelated optimization imports. No LP is run during this check.
