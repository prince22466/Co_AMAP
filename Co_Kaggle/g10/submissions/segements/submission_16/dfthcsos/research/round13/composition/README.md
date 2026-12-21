# Exact inactive-branch completion after actual b6 chemistry fitting

This composition starts on the actual C12 sixth-bit release winner
with **184** live LSB changes. It recalculates symbolic reachability
on the six-bit chart, then changes only the paired high bits of
rotations whose input support is exactly zero. The low four bits
are held fixed, including every chemistry-selected LSB. Taking the
upper five bits is used only to reuse the existing branch-mask
optimizer, not to calculate support. The actual reconstructed
vectors and official E2 match independently after recomposition.

| Actual fitted b6 C12 output | Before forward T/pass | After forward T/pass | Peak ANGLE Q |
|---|---:|---:|---:|
| J7 | 1,239 | 1,141 | 122 |
| J8 | 1,185 | **1,090** | 128 |

The exact chemistry E2 is unchanged at **2.955411511 Ha**. The J8
output changed 1,463 inactive words and all **81,920** simulated
dirty-word/padding/undo applications passed. Its assumed λ=52 cost
proxy is **106.014M**, leaving **147 T/pass** headroom (vs 52 before
completion). This uses the actual C12 fit, not a C projection from
a C16 archive. The unchanged E2 gate remains 0.020 Ha.

Reproduce the exact release archive `RELEASED` from the [R13 sixth-bit
fit](../sixbit/SIXTH_BIT_UNLOCK.md). Add the Round 12 `frontier` and
Round 10 `arch` directories to that PYTHONPATH.

```bash
python "$P/research/round13/composition/complete_after_unlock.py" \
    "$RELEASED" "$OUT/j8-composed"
```
[Exact receipt](receipt.json) · [Lookup replay](exact-check.log).
