#!/bin/sh
set -eu
S13="${1:?s13.csv location}";export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -std=c++17 -O3 geometry.cpp -o geom; g++ -std=c++17 -O3 blocks.cpp -o blocks
python control.py >&2
for k in 0 1 2 3; do for cat in p u v; do
 case $cat in p) guard=0.00000002;;u)guard=-0.000002;;v)guard=-0.050002;;esac
 d=$cat$k;mkdir -p $d;(cd $d && ../geom $k $guard && ../blocks >status.txt)
done;done
python verify.py "$S13"
