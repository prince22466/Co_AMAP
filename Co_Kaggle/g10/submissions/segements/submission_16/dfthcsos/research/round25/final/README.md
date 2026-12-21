# Round 25 champion: E1 passes, E2 falls another 31.12% versus R24

The second profiled b7 R33/B59/C28 geometry was trained on the same
fixed FeMoCo data, with a true matched frozen-geometry control:
**0.238668829 Ha** exact E2 versus **0.271453190 Ha**. The all-groups
fixed-dictionary relaxation cannot reach below **0.090431 Ha**, so
further coefficient refits alone are not the route to the 0.020 Ha gate.

Transfer the independent E1 lattice-and-offset solver to this archive.
The solver learns the first 76 one-body word rows and native offsets
only. Starting E1 0.099942481 Ha drops below the official limit at
step 9 (see matching trace), ending at **0.016992658 Ha** at step 12.
The unchanged word evaluator measured identical E2 **0.238668829 Ha**
before and after. The pinned array comparison confirms unchanged all
1,947 two-body rows, their coefficients, and fixed tree/organizer
shifts, while 2,168 one-body angle words changed. No acceptance
thresholds or molecular reference inputs changed.

The exact recompiled lookup passes all **245,760 dirty/padding
XOR/undo checks**. 9,038 forward Toffolis, 25,055 total, peak ANGLE
Q120, scored Q391, effective normalization **60.718260769**. The
actual **594,826,745.22** product is **5.641306× before rejection**,
**13.9952% under the 691.621M round cap**. Only E2 fails the
chemistry gates. No full official acceptance result and no change
to the verified 1.851791× best.

## Replay
Use the normalized `profiled2` archive from
[the geometry lane](../geometry/README.md) with
SHA `91803fa5a8ceafe2b807b8ef0e87ade43343aebb2f6f721f2b7aa01139153b73`.
Use the round's reproducible one-body and wide compiler module imports.

```sh
python polish_e1.py "$NORMALIZED_PROFILED2" "$OUT/joint-profiled2" \
    --rounds 16 --iterations 32 --arms alternating --max-cost-product 9800000 --stop-at-E1 .0175
python price_polished.py "$OUT/joint-profiled2/alternating.npz" "$OUT/joint-profiled2/priced.json"
python emit_check.py "$OUT/joint-profiled2/alternating.npz" "$OUT/joint-profiled2/priced.json" r25 "$OUT/lookup"
python price_polished.py "$OUT/joint-profiled2/alternating.npz" "$OUT/joint-profiled2/exact.json" --circuits "$OUT/lookup"
```

[Exact joint audit](exact.json) · [Lookup replay receipt](lookup.json) ·
[Matched E1 trace](polish.json) · [Artifact hashes and frozen-array comparison](manifest.json).
