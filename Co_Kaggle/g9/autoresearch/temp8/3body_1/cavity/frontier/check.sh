#!/bin/sh
set -eu
d=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
m=$(CDPATH= cd -- "${1:?pass pinned local_replay directory}" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
g++ -std=c++17 -O3 "$d/frontier.cpp" -o "$tmp/driver"
"$tmp/driver" --fixture | grep -Fx 'fixture true crossing_ids=2 expired_middle=1 minimum_b_minus_a=2 positive_joint=1 negative_each_marginal=1 negative_joint=0'
if [ "${2-}" = rebuild ]; then
 for arm in 0 1; do "$tmp/driver" "$arm" > "$tmp/arm$arm.txt"; cmp "$tmp/arm$arm.txt" "$d/arm$arm.txt"; done
fi
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$m" python "$d/check.py" > "$tmp/receipt.json"
cmp "$tmp/receipt.json" "$d/receipt.json"
sha256sum "$tmp/receipt.json"
