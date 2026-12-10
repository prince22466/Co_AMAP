#!/usr/bin/env bash
set -euo pipefail

cd /data/squares-in-squares-temp2/fq-20261207
printf '%s\n' '0837f21cfc83352891afe00bc71497c5e0a0fa64ce6cfb07b9c801f4b66cd2bb  fq_survey.zip' | sha256sum --check
python3 -m zipfile -e fq_survey.zip survey_input
(cd survey_input && sha256sum --check SHA256SUMS)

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
PYTHONPATH=$PWD "$python_bin" ../survey_input/fq_search.py \
    --binary "$(realpath ../evand/search/packer/target/release/fq)" \
    --sides submission_8_verified_sides.csv --out ../curved_survey --workers 8 --seconds 17 --quick-polish \
    ../survey_input/n*.csv --modes quench kick round shrink
