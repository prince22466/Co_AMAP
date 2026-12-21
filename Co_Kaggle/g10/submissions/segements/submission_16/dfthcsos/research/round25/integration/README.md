# Transfer the one-body gate to an independently improved two-body fit

Start with the exact b7 R33/B59/C28 candidate from the medium E2 lane
(physical rotated archive SHA
`b386e447aa504099af2da092a9af7e3457259c7b842a28e0a37f347293157f6e`).
It has E2 **0.2794900802 Ha**, E1 0.0766516690 Ha, and measured
normalization 65.16961374. E2 was already a 19.34% reduction versus
Round 24's .346503, independent of the one-body procedure.

Run twelve alternating exact lattice and physically legal native
offset steps. No two-body angle or coefficient changed. E1 was
**0.0196700721 Ha at step 5** and **0.0137902662 Ha** on the
independently checked terminal archive. The unchanged FeMoCo word
kernel gives same E2 0.2794900802 Ha. Exact re-emission passed
**245,760** dirty XOR, padding, and undo checks at **8,880 T/pass,
24,739 total Toffolis, peak ANGLE Q120, scored Q391**. The pre-rejection
product is **677.907312M**, or **4.949939× if chemistry passed**.
This makes E2 the only failing official chemistry gate for this
candidate; no full acceptance/score.

With the now-exact one-body words held, follow up with a cautious
margin fit of the native offsets, limiting E1 to at most 0.0188 Ha
so it remains strictly below the competition limit. This physical
refinement moves E1 to 0.0186341017 Ha and normalization to 67.261876
with unchanged E2, still rejecting on E2.

## Replay
```sh
python polish_e1.py "$NORMALIZED_SEQUENTIAL" "$OUT/joint" --rounds 12 --iterations 27 --arms alternating
python price_polished.py "$OUT/joint/alternating.npz" "$OUT/joint/priced.json"
python emit_check.py "$OUT/joint/alternating.npz" "$OUT/joint/priced.json" r25 "$OUT/joint-lookup"
python price_polished.py "$OUT/joint/alternating.npz" "$OUT/joint/exact.json" --circuits "$OUT/joint-lookup"
python margin.py "$OUT/joint/alternating.npz" "$NORMALIZED_SEQUENTIAL" "$OUT/margin" --target-E1 .0188
python price_polished.py "$OUT/margin/margin.npz" "$OUT/margin/priced.json"
python emit_check.py "$OUT/margin/margin.npz" "$OUT/margin/priced.json" r25 "$OUT/margin-lookup"
python price_polished.py "$OUT/margin/margin.npz" "$OUT/margin/exact.json" --circuits "$OUT/margin-lookup"
```

[Matching trace](polish.json) · [Unchanged physical word and exact resource readout](joint-exact.json)
· [Emitted lookup](joint-lookup.json) · [Margin fit](margin-fit.json)

Final margin candidate independently passes all **245,760** lookup
applications, reusing the same 8,880 T/pass count. Measured
pre-rejection cost improves to **650.620696M** (**5.157536× conditional**),
leaving **5.93%** of the round budget while keeping E1 checked at
0.0186341017 Ha. [Margin exact audit](margin-exact.json) ·
[Margin circuit receipt](margin-lookup.json).
