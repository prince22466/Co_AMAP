#!/usr/bin/env bash
set -euo pipefail

cd /data/squares-in-squares-temp2/fq-20261207
printf '%s\n' '60960b9bb9061fe029dee4e554224af6000456d758fe20cdcb2dcc969c54d808  n730_fq.zip' | sha256sum --check
python3 -m zipfile -e n730_fq.zip splice_input
(cd splice_input && sha256sum --check SHA256SUMS)

env_config=$(find /data/squares-in-squares-temp2 -maxdepth 4 -type f -name pyvenv.cfg -print -quit)
if [[ -z $env_config ]]; then
    env_config=$(find /data -maxdepth 3 -type f -name pyvenv.cfg -print -quit)
fi
python_bin=python3
if [[ -n $env_config ]]; then
    python_bin=${env_config%/*}/bin/python
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd input
PYTHONPATH=$PWD "$python_bin" ../splice_input/fq_search.py \
    --binary "$(realpath ../evand/search/packer/target/release/fq)" \
    --sides submission_8_verified_sides.csv --out ../n730 --workers 8 --seconds 24 --quick-polish \
    ../splice_input/splice*.csv
