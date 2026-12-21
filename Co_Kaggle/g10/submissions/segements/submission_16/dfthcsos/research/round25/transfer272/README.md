# Transfer E1 polish to the stronger Round 25 0.272287 Ha chart

The Round 25 geometry lane's measured, physically rotated and fitted
33×59×28 seven-bit chart is the held two-body basis. The input archive
SHA-256 is
`c7ee15cd68e026a10e186b7b8e4d3c4b654d3a25f9e8bce8b009b1d63ef18727`.
The original cost-fit one-body error was 0.099249254 Ha. The generic
exact lattice and native offset alternation passed E1 on the eighth
sweep (0.019337123 Ha). The target-stopped eleventh sweep gives
**0.016744710 Ha** in the unchanged word kernel, with identical
**E2 0.272287417 Ha**. Thus only E2 still fails the independent
0.020 Ha word-based accuracy gates.

All two-body words, two-body arrays, fixed shifts and tree are
byte-identical to the input. The changed one-body word count is 2,054.
The physical shift optimization kept an explicit budget buffer in the
training cap, then repriced the actual finished words independently.
The recomputed circuit bill is **8,954 Toffolis per pass** (24,887
total), **scored Q391**, **peak ANGLE Q120**, all **245,760** dirty
padded XOR and undo checks pass. Measured `lambda_eff=63.6858581733`
yields **619,715,431.37**, equal to **5.414743× before chemistry
rejection** and **10.40%** under the first-rung cap. The exact word
and resource audit rejects E2; no full official verification was
claimed and no fully verified best changed.

Reproduction from the normalized geometry archive above, using the
adjacent one-body lane and the same Round 24 wide emitter helpers:

```sh
python polish_e1.py "$NORMALIZED272" "$OUT/transfer272" \
    --arms alternating --rounds 18 --iterations 42 --max-cost-product 9750000 \
    --stop-at-E1 .017 --keep-checkpoints
python price_and_audit.py "$OUT/transfer272/alternating.npz" "$OUT/exact-transfer272"
```

[Word and offset optimization trace](trajectory.json).

[Exact lookup, word and resource receipt](exact-audit.json) · [SHA pin and frozen equality](pin-manifest.json).
