# Blind n52 mixed-motif mirror clusters

**No gate pass or score change.** Sealed S13 n52 side scalar **7.70710678119**, grid **8.0**, preregistered 90%-recovery gate **7.736396103071**. No archived packing coordinates entered the optimizer. None of the legal tested layouts beat even grid.

## Geometry intervention

Eight independently constructed, exact-legal starts use a 4×4, 5×3, or 5×4 tilted matrix in a rectangular pocket, with adjacent axial banks and deliberately distributed vacancies. There are 15–20 rotated tiles; the initial exact side is 8.00000105 (minor clearance). A shared warm squeeze exposes the stressed contacts. For each of six sizes (6, 10, 14, 18, 22, 26), start from a stress-hot square and choose a common reflecting line. The treatment recursively adds the neighbor suffering the largest predicted new cross-boundary overlap after mirroring; the comparator takes equally many nearest neighbors instead. Mirroring preserves all within-cluster distances and relative geometry; a single collective translation can fit the reflected group back toward the box. A direct, no-mirror branch provides an additional baseline.

The reflector's SAT-gap isometry checked to **6.22e-15**. Both reflection arms use the same seed, pivot, number of moved objects and continuous optimization budgets. The proposals themselves are soft and may overlap; only the final restored unit-square packing undergoes exact three-parser certification.

| Finish | Number of exact certificates | Best side | Median side |
|---|---:|---:|---:|
| Direct, same polish | 8 | 8.004432666613523 | 8.0186533 |
| Stress-triggered mirror | 48 | 8.002909278109830 | 8.1803653 |
| Nearest-neighbor mirror | 48 | 8.002909278109830 | 8.1670261 |

The recruited group differed in **39/48** matched pairs. Stress recruitment reduced pre-polish overlap in **24/48**, with median **3.45025** vs **3.98316** for nearest-neighbor. Final comparison beyond 1e-8: **21 wins / 18 losses / 9 ties**. Median changed near-contact edges after polish: **103.5** vs **102**. The mechanism changes geometry substantially, but the improvement in raw overlap is not a useful proxy for attaining the sealed target. The two best reflected artifacts are byte-identical. This tests one set of mirror proposals and polish, not all possible mixed packings. No incumbent follow-up or transfer.

## Reproduce

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.ultra_benchmark.mirror_cluster mirror_cluster
```

Source: `mirror_cluster.py`. Output: preregistration, `mirror_cluster/receipt.json` (SHA-256 `5cb8b91a7719f62816c8fbbd8a6b0fd5092764ecc4cace15b353e0578be00b01`), and representative CSVs. All eight sources and 104 final layouts passed direct decimal, pandas round-trip, and pandas default-resave routes of pinned Kaggle v20. Independently revalidated all three saved CSVs: reflected winners hash to `f835541218085187d8c4b4c25e4e8fa725126dffe11be52d621a23fb7f978d18`, direct winner `cf3ca36eb4fef5a93f91ba635ad5e13648c8f0d019c56c0170f47b8d9b83d899`. None are offers. No external coordinates or Kaggle action.

Independent replay by Dotty_1 reproduced the full receipt byte-for-byte, and the saved CSVs were separately accepted after direct evaluation and both pandas serialization paths. The stored compact receipt drops optimizer traces; replay regenerates the full one.
