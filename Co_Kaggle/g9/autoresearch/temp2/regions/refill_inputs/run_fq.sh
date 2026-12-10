#!/usr/bin/env bash
set -euo pipefail

cd /data/squares-in-squares-temp2/fq-20261207
printf '%s\n' '67f92473dcb02fd41b39ad026b3cf941cc4246a41f64174a3b509c6f2d456c65  refill_fq.zip' | sha256sum --check
python3 -m zipfile -e refill_fq.zip refill_input
(cd refill_input && sha256sum --check SHA256SUMS)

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
PYTHONPATH=$PWD "$python_bin" ../refill_input/fq_search.py \
    --binary "$(realpath ../evand/search/packer/target/release/fq)" \
    --sides submission_8_verified_sides.csv --out ../refill --workers 8 --seconds 24 --quick-polish \
    ../refill_input/n*.csv --modes quench round soft
