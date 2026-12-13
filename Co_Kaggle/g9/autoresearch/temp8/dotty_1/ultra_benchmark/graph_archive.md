# Blind n19 contact-graph archive comparison

**No score gain or gate pass.** Starting from synthetic poses alone, graph-based archive selection produced measurably broader start geometry but did not find a sub-grid n19 packing. The reference poses were never opened. Preregistered S13 scalar side **4.88561808316**, grid **5.0**, and 90%-recovery gate **4.897056274844**.

## Method and fixed comparison

Motivation: n18 cleared its blind recovery gate from a state ranked 16th by overlap, not an apparently best overlap seed. The new n19 experiment uses a shared pool for both archive policies: 10 matched trials, each six independent pressure baths, 720 sweeps, 19 local proposals plus two whole-layout shears per sweep. There are no replica swaps and no supplied packing coordinates. Snapshot trajectories every eight sweeps; score all at the same n19 gate box, then group duplicates by the same raw contact signature. This produced **5,400 snapshots / 5,228 distinct signatures**.

- Overlap-only: the best 20 by squared overlap per trial.
- Graph archive: same four overlap leaders plus 16 chosen by farthest-point coverage from the best 240 with a fixed quality penalty. The feature vector is a two-round Weisfeiler–Lehman neighborhood histogram with wall contacts and folded bearing classes at nodes, and distance/parallelism classes on contact edges. All eight square rotations/reflections are included symmetrically; tested exact feature equality under D4 and tile renumbering.
- Identical polishing for 20 states in each arm per trial. Compute once for states chosen by both policies: **310 distinct polish calls**; **200 scored cases per arm**.

| Arm | Mean pair contact-graph distance | Best exact certificate (worst of three routes) | Sub-grid |
|---|---:|---:|---:|
| Overlap-only | 0.36640283 | 5.000000080000001 | 0/200 |
| Graph coverage | 0.44029887 | 5.000000080000001 | 0/200 |

Graph coverage increased measured archive diversity ~20.2% and selected states as deep as rank 240; both arms still converged to grid-side answers. In the worst overlap-only trial it improved 5.435628→5.022618, still not useful for the score. This rejects the tested selection policy as a sufficient recovery mechanism on this pool. It does not show that the full raw pool contained no promising state (unselected states were not polished), or that the optimizer could never polish one. With neither arm passing the blind gate, no incumbent-specific refinement or open-size transfer was run.

## Reproduce

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.ultra_benchmark.graph_archive graph_archive
```

Source: `graph_archive.cpp` (includes the pressure replica generator), `graph_archive.py`. Output: preregistration, `receipt.json` (SHA-256 `bfd980b70fd60e1a1bc7f5bf347aa5b75911291bc8a9f5878255795ed2b02883`), and two saved diagnostics. Rechecked actual saved bytes using direct decimal evaluation and both pandas parser routes: `graph_best.csv` SHA-256 `9c6a8a33c0b42549037dc9b08a81042cfeac9b667573ca8b93f22049b87952c3`, `overlap_best.csv` SHA-256 `ebe13e029fcf644701ad4abc526e9450c21cf67608888e0fa871a3bfd38e703c`. Neither is an offer. No Kaggle action.
