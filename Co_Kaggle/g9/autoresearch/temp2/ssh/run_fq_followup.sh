#!/usr/bin/env bash
set -euo pipefail

cd /data/squares-in-squares-temp2/fq-20261207
printf '%s\n' 'a6a0e9aa66b9b82e8ecf5854e96fda845f3d1246e8868acaa0c485d053489f68  fq_followup.zip' | sha256sum --check
python3 -m zipfile -e fq_followup.zip followup_input
(cd followup_input && sha256sum --check SHA256SUMS)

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
"$python_bin" -m autoresearch.temp2.ssh.fq_search \
    --binary "$(realpath ../evand/search/packer/target/release/fq)" \
    --sides submission_8_verified_sides.csv --out ../followup --workers 8 --seconds 18 \
    ../followup_input/shell_seeds.csv ../followup_input/baseline_roots.csv
