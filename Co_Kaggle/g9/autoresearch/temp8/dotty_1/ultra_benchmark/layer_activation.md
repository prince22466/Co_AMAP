# Staged activation of cross-label square collisions

**Calibration only. No production or score gain.** Two permanent label sets contain separate full-size unit squares at all times. Some between-label overlaps are initially allowed in the search objective, not in final evaluation. There are no duplicate poses representing one tile.

## Geometry and matched schedules

The positive n5 fixture starts with a legal three-corner layer and a legal independent corner-plus-diagonal layer. The layers occupy common space: the stored combined initial fixture fails pinned v20 on a cross-label overlap even though both layers verify separately. The independent frozen cold n10 fixture generator constructs two legal five-square layers using separate seeded placements. The combined sample likewise fails v20 on cross-label overlap. Analytic compact witnesses are checked separately; their poses are not optimizer inputs.

The label schedule leaves same-label stiffness 1 and ramps cross-label stiffness **0 / 0.06 / 0.24 / 0.63 / 1**. The principal control applies a uniform weight to all pairs so that the **sum of pair weights is identical** at every stage (not that the penalty value is identical). The second control keeps all pairs at full stiffness throughout. Same box offsets, squared wall penalty, polygon loss, and evaluation caps **180 / 250 / 300 / 390 / 500**. Final weights are 1 for every pair in every arm; the exact repair has no labels.

Summed stiffness schedule, labels and matched uniform:

| Count | Same-label / cross-label pairs | Sum of weights through stages |
|---|---:|---|
| n5 | 4 / 6 | 4 / 4.36 / 5.44 / 7.78 / 10 |
| n10 | 20 / 25 | 20 / 21.5 / 26 / 35.75 / 45 |

Weighted gradient error versus directional finite differences: **7.06e-9**. The all-ones label implementation exactly reproduces the original objective and gradient in the audit. Unweighted overlap area is tracked separately for same- and cross-label collisions across the stages.

## Results and mechanism check

All **192** final layouts pass the three in-script pinned-v20 parser routes. Compact recoveries only:

| Fixture and gate | Label schedule | Uniform matched stiffness | Always full |
|---|---:|---:|---:|
| Planted n5 below 2.7090 | 5/16 | **10/16** | **10/16** |
| Frozen cold n10 below 3.70825 | 0/48 | 0/48 | **1/48** |

n5 best sides: **2.70798337177 / 2.70769555087 / 2.70750259699**, in the table's arm order. n10 best sides: **3.70853250719 / 3.70838743861 / 3.70807058366**. None beat pinned S13 n10 **3.7071067811865476**. Although the n10 labelled median side was 3.88366 versus 3.94318 / 4.00059, the strict surface does not improve.

The delayed interaction did alter the trajectory. Median raw n10 cross-label overlap starts at **2.705391** across the common inputs. At the end of each labelled stage it is **2.705391 / .034928 / .036507 / .005906 / .002871**; median within-label overlap rises from zero to **.000378** by the last un-repaired stage. In the equal-summed-stiffness uniform arm, the first stage already cuts median cross overlap to **.001228** (last **.001922**), while within goes **.000157** to **.000477**. Thus the intended overlaid mechanism is working, but it does not help the strict cold diagnostic. Do not advance to production.

## Replay

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.ultra_benchmark.layer_activation layer_activation
```

Sources: `layer_activation.cpp`, `layer_activation.py`, and the earlier polygon flux modules. Primary `layer_activation/receipt.json` SHA-256 `e915b6600d6ecd5e61365df9832b8cc58b511b12cf25a0d54f1bb06eea6f6ea3`. Independently revalidated all twelve emitted CSVs (positive controls, separate initial layers, and six arm exemplars) through **four** paths: exact original decimal, Python float repr, pandas round-trip, and pandas default-resave. Labelled n10 best SHA-256 `faa26efb8f7e1b8dca46ea0df03010d5d2a2d3fadfbbd38abfa1205457337572`, full best `6c97eb6eb1cd359ec90ec1b77a4d70059755084dcb9dd878ec45b43f9a850fa8`. Neither is an offer. No external coordinates or Kaggle action.

Independent four-route transcript: `layer_activation/four_route_audit.json` (SHA-256 `bd24cae8f01feb37293ddab70c31b8b302f23f98640a5cf6ec10c9d94c2f1aa3`). Reproduce with `python -Wignore -m autoresearch.temp8.dotty_1.ultra_benchmark.layer_four_audit layer_activation`. A clean separate primary replay took **8.636 s wall / 15.845 s user / 0.492 s sys** and matched the primary receipt and all twelve CSVs byte-for-byte.
