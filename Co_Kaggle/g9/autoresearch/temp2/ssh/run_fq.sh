#!/usr/bin/env bash
set -euo pipefail

cd /data/squares-in-squares-temp2/fq-20261207
printf '%s\n' '85bcfbd1cef1d9f23f90cb755bc817450fb862313f00d2c725d3fa3c6751740b  fq_inputs.zip' | sha256sum --check
python3 -m zipfile -e fq_inputs.zip input
cd input
sha256sum --check SHA256SUMS

env_config=$(find /data/squares-in-squares-temp2 -maxdepth 4 -type f -name pyvenv.cfg -print -quit)
if [[ -z $env_config ]]; then
    env_config=$(find /data -maxdepth 3 -type f -name pyvenv.cfg -print -quit)
fi
python_bin=python3
if [[ -n $env_config ]]; then
    python_bin=${env_config%/*}/bin/python
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$python_bin" -c 'import numpy, scipy; print("Python numerical dependencies ready")'

fq=$(realpath ../evand/search/packer/target/release/fq)
printf '4 2.05\n0.51 0.51 0\n1.53 0.51 0\n0.51 1.53 0\n1.53 1.53 0\n' > ../control.pack
"$fq" quench --in ../control.pack --out ../control-out.pack --loosen 1 --deadline 8
"$python_bin" -c 'from pathlib import Path; s=float(Path("../control-out.pack").read_text().split()[1]); assert 2 - 1e-8 < s < 2.00001, s; print("Control side", s)'

"$python_bin" -m autoresearch.temp2.ssh.fq_search --binary "$fq" \
    --sides submission_8_verified_sides.csv --out ../quench --workers 8 --seconds 18 \
    baseline.csv seeds_030.csv seeds_065.csv
