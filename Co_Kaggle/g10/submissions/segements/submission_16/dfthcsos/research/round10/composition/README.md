# Compose orbital reseeding with exact lookup rebasing

This is an actual composition on the **same** R10 two-sweep diverse
orbital archive, not a combination of separate best numbers.

| Encoder for this exact table | Emitted T per ANGLE pass | Peak ANGLE Q | Scored Q | λ=52 cost proxy |
|---|---:|---:|---:|---:|
| Stock J7/L6 baseline | 1,245 | 115 | 368 | 107.889M |
| Best tested stock J9 | 1,128 | 125 | 378 | 106.221M |
| J9 quotient rebase | **1,106** | 125 | 378 | **105.356M** |

The unchanged official word evaluator reports **E2=4.4259198004 Ha**.
The unchanged 0.020 Ha gate is missed by 221×; the scenario cost has no
standing as a full score. The nine exact circuits passed 73,728 dirty
word/padding applications, with forward and undo. At λ=52 the J9 proxy
cap is 1,271 forward Toffolis, leaving 165 T/pass in this scenario.

Reproduce the two-sweep diverse archive from [geometry](../geometry/ADDRESS_CONDITIONED_RESEED.md),
then apply [the rebase sweep](../arch/LOOKUP_REBASE.md) to that NPZ.
The [compact receipt](receipt.json) keeps the winning per-batch layout,
pinning the original diagnostic bytes and exact replay; the sweep script
reconstructs the full grid.

The geometry lane's four-sweep continuation also composes: direct
re-emission on that different archive at **4.0121351845 Ha** again
found **1,106 forward T**, peak ANGLE Q125 and the same λ=52 proxy.
The [continuation receipt](further-receipt.json) and separate
[exact replay log](further-exact-check.log) pin that result. Both remain
chemistry rejects.
