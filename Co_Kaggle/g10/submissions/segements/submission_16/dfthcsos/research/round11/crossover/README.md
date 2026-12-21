# Transfer compact groups as a same-label portfolio

This test asks whether the strongest six-sweep R10 diverse fit contains
weak groups that can be swapped with older or independently optimized
groups **without changing the low-three-bit structure**. Each donor has
identical per-address low-label words, shape, chart and bit width. Only
the corresponding complete group is a candidate; no per-slot mixing or
reordering is allowed. At each group update, the weights-only incumbent
and every donor use the same exact rank-capped PSD block solve with the
current FeMoCo residual. Accept only strictly higher exact block gain.
There are three matched sweeps in each arm. The compiler counts actual
lookups on every final table; no full score is attempted on chemistry
rejects.

## Reproduction

Use the Round 9 template environment and the same pinned organizer data.
Set `SEED` to the Round 10 further diverse archive. In order, the four
`DONOR` paths are Round 10 two-sweep diverse, two-sweep diverse-keep12,
static-label branches, and Round 9 adapted-low3. All inputs are hashed in
the receipt. `OUT` must not exist.

```bash
python "$P/research/round11/crossover/group_portfolio.py" "$S14" "$SEED" \
    "$OUT" "$DONOR1" "$DONOR2" "$DONOR3" "$DONOR4"
```

All three arms ended at exactly **3.9954789004 Ha** and **1,245
forward Toffolis per ANGLE pass**, with zero crossovers in 81 group
updates. This is a negative result for whole-group reuse from these
four ancestors at the chosen matched start, not a result about per-row
mixing, external donor fits, or all possible group replacements.
See the [receipt](receipt.json).
