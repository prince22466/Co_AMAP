#!/usr/bin/env bash
# Run from Temp 8 scratch repository Co_Kaggle/g9.
set -euo pipefail
out=${1:-/tmp/temp8-front-replay}
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$PWD:$PWD/../..:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"/{final,certified_final,early_reserved}
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
g++ -O3 -std=c++17 "$here/front.cpp" -o "$tmp/front"
for params in '5 2.708 0 441 72 24' '10 3.708 0 442 72 24' '19 4.88560 1 444 72 24' '20 4.99970 1 446 72 24'; do
    read -r n box kind seed trials beam <<< "$params"
    pids=()
    for arm in '0 1 0 corner' '1 1 0 four' '1 1 1 suspension'; do 
        read -r four one suspension name <<< "$arm"
        stem="$out/final/n$n$name"
        "$tmp/front" "$n" "$box" "$kind" "$seed" "$trials" "$beam" "$four" "$one" "$suspension" >"$stem.json" 2>"$stem.log" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
done
python -m autoresearch.temp8.dotty_1.ultra_front.events "$out/final" "$out/certified_final" | tee "$out/certified_final/run.log"
python -m autoresearch.temp8.dotty_1.ultra_front.early "$out/final" "$out/early_reserved" | tee "$out/early_reserved/run.log"
