# Exact R29 B69/C24 four-group chemistry and resource audit

Move up to four groups jointly, with matched frozen coefficient work and
independent re-evaluation of each accepted exact word proposal
([profile method and controls](../profile/README.md)). The matched starting
geometry refit has E2 0.117176278 Ha. The final exact E2 is
**0.112000377 Ha**, **4.42% lower** than the
matched frozen arm and **12.89% lower** than the R28
joint diagnostic. This is still above the immutable **0.020 Ha** gate.

With the same fixed-angle geometry, the unmodified word kernel confirms
one-body error **0.018825380 Ha**, passing 0.020 Ha. The actual
ANGLE family has **11,119 T/pass**,
**29,493 total T**, peak ANGLE **Q122**, and
**Q409** scored. All **491,520** isolated
dirty/padding/XOR/undo checks pass. E1 polish leaves all 2,277 two-body rows
and coefficients unchanged. The subsequent group-local orthogonal change
leaves all ANGLE words, the two-body Gram, the E1 contraction, and the gap
unchanged; it uses the same emitted circuit without recompilation.

| Physical tally | Before orthogonal change | After |
|---|---:|---:|
| Effective normalization | 57.211330438 | **55.803642440** |
| Pre-rejection arithmetic cost (M) | 690.119511 | **673.139082** |

The rotated arithmetic cost is **4.985002× pre-rejection
only**, below the first-rung budget by **2.67%**. E2 fails,
so this is not a full official pass. Verified best remains 1.851791×.

## Reproduce

Use the normalized cohort chart SHA
`a7a02643ea22fb663927791325eca77f74f2cd6ace364c839847740d5db9e4bb`, produced via the profile recipe.
Run [qualify_wide.sh](../controls/qualify_wide.sh) with the R29 and R28 method
imports, the unmodified organizer verifier, and the R25 lattice polish.
Use the same exact emitted receipt when performing the orthogonal variation.

```sh
bash qualify_wide.sh "$NORMALIZED_R29_COHORT" "$OUT/joint"
python orthogonal_lcu.py "$OUT/joint/polished/alternating.npz" "$OUT/joint/exact/receipt.json" "$OUT/rotated" --steps 60
```

Rotated physical archive SHA: `83abb12087b5047fb0a265d2a1b1e04d0936980b59ae8872143ed29e1916a010`.

[Exact emitted ANGLE and words](exact.json) · [Frozen E1 invariants](manifest.json) ·
[Normalization](normalized-input.json) · [E1 trace](polish.json) ·
[Lossless rotation and replacement word audit](rotation.json).
