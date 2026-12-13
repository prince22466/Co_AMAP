# Independent row phases: negative pilot

This tests whether axis-aligned rows can recover more tiles around the
existing tilted core if neighboring regions can choose different vertical
offsets. Each vertical band is separated from its neighbors by the full
unit-square width constraint. The code clips the core's forbidden center
intervals at each sampled row, greedily fills each band for each of 12
offset choices, then chooses up to three bands by dynamic programming.
The same offsets and placements provide the one-band control.

| Contest target | Best one phase | Best 2–3 bands | Full improving offer |
|---:|---:|---:|---:|
| 738 at side 27.65696997 | 712 | 712 | none |
| 794 at side 28.66698316 | 771 | 768 | none |

Counts are geometric screen results, not approved layouts. The six target
trials used 1,850 fitting donor placements and 701,150 band intervals.
The n=5-only positive control produced 10 squares of side 3.75000004,
which pinned v20 accepted directly and after float64 round-trip. This does
not improve the actual Submission 13 n=10 group. No official result or
candidate change.

Independent phases alone do not bridge the deficit for these fixed-core
donors. Avoid scaling this search. The other lane's new shared-strip
experiment around n=308 is a different topology and should not be duplicated.

## Reproduce from Co_Kaggle/g9

```sh
export PYTHONPATH=.
D=autoresearch/temp8/dotty_1
B=submissions/submission_13.csv
O=/tmp/temp8-split
mkdir -p "$O"
g++ -std=c++17 -O3 -Wall -Wextra -Werror "$D/split_infill.cpp" -o "$O/split"
head -6 "$B" > "$O/control.csv"
python "$D/row_infill.py" "$O/control.csv" "$O/split" "$O/control-offer.csv" --focus 10 --side 3.8
for t in .001 .05 .5; do
  python "$D/row_infill.py" "$B" "$O/split" "$O/738-$t.csv" \
    --focus 738 --side 27.65696997 --max-core 1000 --donors 737 738 --tilt-degrees "$t"
  python "$D/row_infill.py" "$B" "$O/split" "$O/794-$t.csv" \
    --focus 794 --side 28.66698316 --max-core 1000 --donors 793 794 --tilt-degrees "$t"
done
```

Submission 13 SHA-256: `ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616`.
