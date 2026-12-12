# Blind n66 reverse deletion from multi-chamber parents

**No gate pass or score change.** Sealed S13 n66 scalar **8.65685424949**, grid **9.0**, preregistered 90%-recovery gate **8.691168824541**. No archived packing coordinates entered the optimizer. The strongest run came from the random-removal control, not the targeted intervention.

## Generator and matched comparison

Construct eight legal 69–70-square parents in the side-9 family using a grid backbone with two or three staggered chambers. Chamber contents are either a short tilted matrix or an independently constructed five-square pinwheel. This is not a single central tilted block. For each of four paired deletions, draw the same stress-weighted root in the parent's proximity graph. Remove exactly 3–4 connected vertices. The targeted arm ranks each possible added vertex by how much it lowers sampled horizontal/vertical chord excess plus residual compressed SAT contact stress. The matched control selects a random boundary vertex in the same graph with the same root and deletion count. Then all remaining tile positions and bearings move, through the same five coarse-to-fine target boxes and identical iteration caps. At every fit stage retain only independently repaired and pinned-v20-verified contenders.

## Results

All eight synthetic parents and **64/64** final results passed direct decimal, pandas round-trip, and pandas default-resaving. None meet the sealed gate. Targeted cut differs from random in all 32 paired runs.

| | Targeted | Random connected-cut |
|---|---:|---:|
| Best exact side | **8.999968409747536** | **8.710692712416916** |
| Median predicted postcut overloaded chords | 30 | 40 |
| Median predicted compressed SAT stress | 0.19398281 | 0.19869278 |

Targeted reduced sampled chord overload in 12 matched pairs and increased it in none; it reduced compressed SAT stress in 25/32. Those proxy gains did not find the best fit. On the strongest triple-pinwheel seed (trial 3 / cut 3), both arms had zero overloaded sampled chords; random deleted [59, 66, 54] and fit to **8.710692712416916**, recovering **84.31%** of the known sub-grid improvement, still **0.0195238878759** above the 90% gate. No further polish or transfer. This is a finite generator and selection negative, not an arbitrary-placement bound.

## Reproduce

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.ultra_benchmark.reverse_cut reverse_cut
```

Source `reverse_cut.py`. Output: preregistration, `reverse_cut/receipt.json` (SHA-256 `53249e1c4cc96edf7f1d06606d6808ccd7c4779c52e14692082df121e73c73af`), and two saved diagnostics. Independently revalidated raw CSV bytes through all three routes: random winner hash `37fae79d84bdad5d5f10e7afa8136bb3e7683c4940921d0e2a2301a88d0c9857`, targeted `ed0208d6aa236c38874225bd823dc0798bcac1116a9c7381bf2cafb0dfdeafb7`. Neither is an offer. No external coordinates or Kaggle action.

Independent replay by Dotty_1 reproduced the full receipt byte-for-byte; the checked-in compact receipt omits optimizer traces. The highest-ranked CSVs were separately accepted after direct evaluation and both pandas serialization paths.
