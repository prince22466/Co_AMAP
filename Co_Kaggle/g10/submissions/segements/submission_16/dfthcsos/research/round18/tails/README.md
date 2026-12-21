# Same-word refit and orbital-tail ablations

On the exact [R17 R20/B31/C15 checkpoint](../../round17/aspect/README.md), **change only U/channel coefficients**, not the one- or two-body angle words. Five forward cyclic PSD sweeps reduce E2 from 2.951783 to **2.291381 Ha** (22.37% lower), confirmed by the unchanged official molecular word kernel. Assembled Gram numerical rank remains 300 at relative cutoffs 1e-6 to 1e-12. The J8 lookup stays at **1,061 T/pass**, Q128, and passes 81,920 dirty XOR/undo applications. The hypothetical λeff=52 score is 104.290M, but no physically accepted compact score is implied. Five sweeps at fixed geometry are not a matched comparison to other two-sweep continuation schedules.

## Does the useful chemistry come from physical tails?

Keep the K largest components per orbital and renormalize; compare all masks under the same three forward cyclic PSD sweeps. This is a **continuous diagnostic**, not quantized or scored, so neither its resources nor its word feasibility is assumed.

| Input | Mean squared amplitude discarded at K=2 | K=2 refit E2 | K=4 refit E2 | Full-geometry refit E2 |
|---|---:|---:|---:|---:|
| R16 completed R27 compact winner | 24.784% | 2.785159 | 2.850540 | 2.861140 |
| R16 29 shared rotations R27 atlas | 5.381% | 2.721514 | 2.712276 | 2.712276 |
| R17 coverage-guided R20 atlas | 0% | 2.352132 | 2.352132 | 2.352132 |

For the first checkpoint, adding back the old tails is not automatically beneficial: after the matched short refit, truncation improves E2, despite increasing the carried-coefficient error from 2.863325 to 3.051337 Ha before refitting. For the rotated checkpoint, the advantage from retained tails after refitting is only 9.24 mHa. This does not imply that tails are unnecessary. The [R17 structural obstruction](../../round17/structural/README.md) rules out these exactly sparse families as final solutions; here their incumbent tails do not cover the missing chemistry effectively.

[Exact refit receipt](exact-refit-five.json) · [Compact](compact27.json) · [Rotated](rotated27.json) · [R20](r20.json).

Use the [R16 setup](../../round16/general/README.md); the R27 compact and rotated anchors are its exact J8 checkpoints, and R20 is the exact R17 retargeted J8 checkpoint. The tools use the fixed-rank refit from Round 12.

```bash
python orbital_tail_ablation.py "$S14" "$ARCHIVE" tails.json --sweeps 3
python exact_refit.py "$S14" "$R20_J8" "$OUT" --sweeps 5
```

Another ten sweeps from the exact five-sweep archive reach **2.235495 Ha** (24.27% lower from the R17 seed), at the identical 1,061 T/pass and rank 300. Last sweep gains only 1.91 mHa, while the remaining gap to the chemistry gate is 2.2155 Ha. [Fifteen-sweep receipt](exact-refit-fifteen.json) records the continued fit; the printed trace starts at the five-sweep checkpoint. This is a new fixed-word chemistry diagnostic, not a new official solution.

```bash
python exact_refit.py "$S14" "$OUT/diagnostic.npz" "$OUT_MORE" --sweeps 10
```
