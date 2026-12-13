# n56 soft-to-rigid transfer, first reserved precursor checkpoint

**No legal sub-8 n56 and no n58 attempt.** This is the larger-count transfer of the independent n26 shape-continuation calibration. Each of 20 fresh starts is used in three matched arms: fixed-inradius rounded→hard, hard throughout, and equal-area rigid growth. Ten starts are broad uniform random and ten are continuous farthest-point disk-spaced starts. No S13 poses, donor poses, or previous n56/n58 restart layouts are read. The arms retain the 115,000-step n26 schedule, pressure, noise, and caps without alteration. The broad phase discards only pairs beyond the largest possible interaction diameter, so it leaves the exact path equations intact. 200 numerical directional checks matched analytic gradients within 2.73e-7 and matched the full unpruned force calculation exactly on the same states.

| Method | Best exact legal n56 after restoration | Best exact after matched hard polish | Strict n56 <8 |
| --- | ---: | ---: | ---: |
| Rounded → hard | 8.0000034462160 | 8.000000210000001 | 0/20 |
| Always hard | 8.0000025425713 | 8.000000210000003 | 0/20 |
| Equal-area rigid growth | 8.0000022940926 | 8.000000209999984 | 0/20 |

The two start classes both fail independently. All 69 archived packings keep all 56 full unit squares and pass four stored-byte parser routes. The main run uses 3,542,000,000 common all-pair bounding tests per arm; near-geometry evaluations vary with the actual trajectories (256.0M, 215.5M, 238.9M). First-run native thread CPU seconds: 19.872 rounded, 18.509 hard, 19.399 area-growth (57.780 total). Each method's best three restored nominal endpoints gets the same bounded hard-spacing polish, with provably unreachable pairs omitted.

The rounded motion reaches materially different graphs (median 130 same-start nearest-center edges differ from hard, 131 from growth; mean 5.35 tiles >12° versus 1.40 and 1.55). But all nine tightened leaders still carry a full eight-unit central chord. Rounded disk-spaced seed 15 has 15 tiles >12° and retains an eight-member x-chord even with each bearing moving independently by ±0.10 rad and each x center by up to 0.446646 in this conditional certificate. The observed grid tie is not a guard/padding artifact, and differing contact graphs did not suffice. Rounded loses 16 of 20 matched exact-side comparisons versus hard and 15 versus area growth. The stated gate therefore stops this transfer, not n56 in general.

Reproduce from `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
D=/tmp/n56-soft-replay
python -m autoresearch.temp8.dotty_1.n56_soft_transfer.native "$D"
python -m autoresearch.temp8.dotty_1.n56_soft_transfer.score "$D"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/final"
python -m autoresearch.temp8.dotty_1.n56_soft_transfer.summary "$D/final" "$D/outcome.json"
diff -qr --exclude=receipt.json autoresearch/temp8/dotty_1/n56_soft_transfer/final "$D/final"
```
For a cheaper independent verification, copy or link the saved timestamp-free `native_chunks/` and measured `native_cpu.json`, then begin at `score`. Intermediate soft poses are included only as provenance and are never scored.

## Archived evidence

From `Co_Kaggle/g9`, extract `tar -xJf autoresearch/temp8/dotty_1/check_0943/n56-phasehub-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `463b1e780922047b93fee9ba297ba99d20087a8202e548de1785bdaa0adf9c48`. The n56 native chunks and large primary receipt can be regenerated with the commands above rather than pulled from the archive. Hard endpoint CSVs and the compact comparison are included.
