#!/usr/bin/env bash
# Run from handoff directory. Private FIT traces/configurations and corrected-V71,
# integrated-V72, source-pinned V74 notebooks must already be locally authorized.
set -euo pipefail
: "${PYTHON:=python3}" "${REPO:?set to Co_AMAP root}" "${FIT_INDEX:?set to generated FIT manifest}" "${V71:?notebook path}" "${V72:?notebook path}"
: "${HURDLE:?exact V74 positive-gain notebook path}" "${R3:?exact V74 joint safety notebook path}" "${OPENER:?V74 PMF-opener notebook path}"
"$PYTHON" build.py "$HURDLE" value.ipynb
"$PYTHON" build_dose.py "$OPENER" dose.ipynb
"$PYTHON" build_integrated.py dose.ipynb integrated.ipynb
"$PYTHON" test_value.py
"$PYTHON" test_protocol.py
mkdir -p dayvalue parent r3 dose
for case in "$@"; do
  for arm in parent dayvalue r3 dose; do
    case "$arm" in parent) src="$HURDLE";driver=benchmark.py;; dayvalue)src=value.ipynb;driver=benchmark.py;; r3)src="$R3";driver=dosebench.py;; dose)src=dose.ipynb;driver=dosebench.py;; esac
    pin=$("$PYTHON" -c 'from pathlib import Path;import hashlib,sys;print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())' "$src")
    "$PYTHON" "$driver" --repo "$REPO" --fit-index "$FIT_INDEX" --v71 "$V71" --v72 "$V72" --arm v74 --case "$case" --notebook "$src" --pin "$pin" --out "$arm/$case.json"
  done
  case "$case" in tr-count01|tr-count04|tr-count05|tr-count07)
    mkdir -p integrated
    pin=$("$PYTHON" -c 'from pathlib import Path;import hashlib;print(hashlib.sha256(Path("integrated.ipynb").read_bytes()).hexdigest())')
    "$PYTHON" dosebench.py --repo "$REPO" --fit-index "$FIT_INDEX" --v71 "$V71" --v72 "$V72" --arm v74 --case "$case" --notebook integrated.ipynb --pin "$pin" --out "integrated/$case.json";;
  esac
done
"$PYTHON" summarize.py dayvalue dose integrated
"$PYTHON" lag_audit.py
"$PYTHON" audit_integrated.py
"$PYTHON" learner.py dose-summary.json "$FIT_INDEX"
