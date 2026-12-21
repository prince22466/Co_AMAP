# Round 14: C11 vs C12 on exactly the same sixth-bit transactions

This fixed-FeMoCo diagnostic varies the number of weight factor
channels (C), not the circuit/verifier interface. Both arms start
from the same [J8-completed zero-LSB b6 words](../../round13/encoding/README.md)
and truncate the archived C16 group Grams in their physical singular
bases. The C12 arm records two slates of 30 transactions, at most
16 distinct addresses per transaction. C11 replays the **same 60
bit-flip proposals in the same order**. This measures C11 at the
C12 proposal slate, not an independently tuned C11 search.

Each arm applies its own exact chemistry and resource guards.
Both freeze one-body words and all five original angle bits. Both
accept the same 21 proposals, leaving exactly 313 active new bits;
the complete final angle tables and reconstructed orbitals are
array-exact between the arms. Within each rank, the matched weight-only
control follows the same group visits and freezes all words.

| Channels | E2, frozen bits (Ha) | E2, released (Ha) | J8 T/pass / peak width | J8 scenario headroom | J8 scenario cost |
|---:|---:|---:|---:|---:|---:|
| 11 | 3.096469681 | 2.936470453 | 1,087 / 128 | 183 T/pass | 104.568M |
| 12 | 3.096464425 | 2.936465922 | 1,087 / 128 | 150 T/pass | 105.895M |

C11 costs 0.004530 mHa in chemical accuracy but reduces the projected
cost by 1.254% at the same actual lookup count. J7 gives identical
1,242 T/pass and 122 ANGLE qubits in both ranks. Scenario projections
use `lambda_eff = 52` and are **not verified scores**. Neither fit
passes the 0.020 Ha E2 gate. All four emitted exact candidate/control
sets passed 81,920 dirty-input, padded-address and inverse
applications each. R14 C12 reproduces the R13 archive digest
`fd7634397c3040e52501f35d07c5423b0fcf8d5a91ebca0648edfd7fbd09add8`.
No official default-shot verifier or E1 pass is claimed.

[C11 fit](c11-receipt.json) · [C12 fit](c12-receipt.json) ·
[Exact C11](c11-exact.log) · [Exact C12](c12-exact.log) ·
[Identical offer slates](offers.json)

## Why the same-geometry gain remains small

For the common final dictionary, the 621 packed quadratic orbital
vectors span 617 independent directions (SVD cutoff (2\times10^{-10})
relative to the leading value). Dropping **all** group-locality
constraints gives an optimistic floor: allow one arbitrary PSD
operator on the union of those directions. The unrestricted-rank
floor is **1.381570 Ha**; imposing global rank 297 instead raises it
to **1.381574 Ha**. Thus channel count is not the main obstacle on
these exact words. This is a fixed-dictionary numerical lower bound;
another geometry can perform differently.

For a separate optimistic row-change bound, project the molecular Gram
on both sides onto the complement of the existing span. If (m)
orbital rows are replaced or added, the candidate Gram compressed onto
that complement has rank at most (m), even with unlimited cross-group
coupling and full refitting. The best PSD tail is 20.2567 mHa for
(m=168) and 19.9844 mHa for (m=169). So even this relaxation implies
**at least 169 changed or additional rows** from this exact checkpoint.
It deliberately omits cross terms and is only a necessary condition.
C11's formal rank ceiling is 297, just seven above the unrestricted
necessary 290; its near parity here does not establish that it will
suffice at chemistry-level fit.

[Geometry audit](geometry-audit.json)

## Reproduce

Use the unchanged official S14 and exact organizer FCIDUMP as in
[Round 13](../../round13/sixbit/SIXTH_BIT_UNLOCK.md). Set `NATIVE_J8` to
the Round 13 [completed native J8 embedding](../../round13/encoding/README.md),
digest `efc446a057a50fbd8482379b9ff79182c847113d95eb279b2017ca193bdc3681`.
Use the round 13 runtime and dependency setup, then add its sixth-bit
script to `PYTHONPATH`. Provide a fresh output directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R="$P/research"
export PYTHONPATH="$R/round13/sixbit:$R/round12/rank:$R/round10/arch:$R/round9/template:$PYTHONPATH"
python "$R/round14/rank/rank_unlock.py" "$S14" "$NATIVE_J8" "$OUT/c12" \
    --rank 12 --rounds 2 --limit 30 --edits 16 --check --offers-out "$OUT/offers.json"
python "$R/round14/rank/rank_unlock.py" "$S14" "$NATIVE_J8" "$OUT/c11" \
    --rank 11 --rounds 2 --limit 30 --edits 16 --check --offers-in "$OUT/offers.json"
python "$R/round14/rank/rank_audit.py" "$S14" "$OUT/geometry-audit.json" --extension \
    "$OUT/c11/released.npz" "$OUT/c12/released.npz"
```
