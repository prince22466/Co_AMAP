# Exact dormant-angle compilation on the stronger R16 atlases

Apply the unchanged [native dormant-angle optimizer](../../round16/general/README.md) to four additional fixed FeMoCo inputs. This run uses the same caps and search parameters at each input. All live words and the first 76 one-body words are fixed byte for byte. Every J7 (90,112 applications) and J8 (81,920 applications) emitted lookup passed padded dirty XOR/undo, and word-kernel E2 was unchanged. These are exact lookup results, not full official scores.

| Input | Unchanged E2 (Ha) | J7 forward T/pass | J8 forward T/pass | Lower projected cost (λeff=52) |
|---|---:|---:|---:|---:|
| [R27 pair + direction reward, 315 directions](../../round16/diverse/coverage-0p06-pair0p5.json) | 3.448583 | 1287→1096 | 1212→1069 | 104.579M (J7) |
| [R27 direction reward, 382 directions](../../round16/diverse/coverage-0p09.json) | 3.607363 | 1285→1123 | 1196→1055 | 104.627M (J8) |
| [R22 unpenalized forest, 212 directions](../../round16/shape/r22b27c14.json) | 3.321713 | 1273→1108 | 1193→1039 | 103.498M (J8) |
| [R14 unpenalized forest, 215 directions](../../round16/shape/r14b43c22.json) | 2.617576 | 1260→1070 | 1185→1041 | 115.618M (J7) |

The two stronger coverage checkpoints now have 168 and 182 J8 Toffolis per pass of scenario headroom (cap 1,237). The wider R14 fit is still outside the resource scenario even after exact completion. None meets the 0.020 Ha E2 gate. Inactive bits in these checkpoints may no longer follow earlier paired/template masks; do not assume those old masks in later geometry routines.

[315-direction receipt](pair315-receipt.json) · [382-direction receipt](leverage382-receipt.json) · [R22 receipt](wide22-receipt.json) · [R14 receipt](wide14-receipt.json).

Use the [R16 setup](../../round16/general/README.md), mapping each archived input from the linked recipes:

```bash
python "$R/round16/general/native_completion.py" "$ATLAS_NPZ" "$OUT" --check
```
