# Recent SquareMath upper bounds vs pinned S13 (2026-12-12 UTC)

**No external coordinates fetched; no genuine score gain, submission or size
reservation.** Read the [SquareMath changelog](https://squaremath.org/changelog.html)
through its December 12 entry. The scalar receipt compares 31 confirmed
upper-bound entries over 27 distinct counts: Dec 5 T-347–354, Dec 11 T-390,
Dec 7 admissions T-368–370 (older publications), and the Dec 1–2 superseded
n264 refinements. Distinguish publication date from admission date. It is not
a fresh audit of every historical result through 1,000.

## The two actual public-to-S13 gaps

| Square count | Exact S13 side | Confirmed public upper side (prefix) | S13 minus public | Conditional direct v20 score gain |
|---:|---:|---:|---:|---:|
| 264 | 16.772168302260267… | 16.770288527715173… | .001879774545094… | .000115692125730 |
| 298 | 17.778174593052040… | 17.776880389305221… | .001294203746819… | .000074971210096 |

Both rows use the full exact rational sides from [T-390](https://squaremath.org/result/t-390.html)
rather than nearest 12-digit printed text; the register independently checked
physical feasibility, not optimality. For the other 25 counts, the biggest
absolute difference against S13 at the best checked recent scalar was
1.70e−11, with S13 slightly shorter at n261. In particular
[T-349 n234](https://squaremath.org/result/t-349.html) is
15.804554977481781… versus S13 15.804554977481999…: the advertised .0183
was against the earlier catalog, not our baseline. The [T-368 n228 algebraic
witness](https://squaremath.org/result/t-368.html) already matches current
S13 (unlike the older S6 baseline). [T-389 n209](https://squaremath.org/result/t-389.html)
gives an exact side and quarter-turn symmetry of T-347’s existing arrangement,
not a new geometry. [T-391 n26](https://squaremath.org/result/t-391.html)
and [T-380 n161/188](https://squaremath.org/result/t-380.html) are lower bounds,
not packings. A lower Kaggle side-only report at n264 is not a public witness.

The pinned v20 evaluator’s 1,000-row recomputation is counterfactual only:
both scalar replacements would move 22.077132078057012 to **22.076941414721183**,
gain **.000190663335826**, about 0.5135% of the .037132078057012 needed to
reach 22.04. Distinct destination deduplication (minimum legal assumed
length) shows **exactly the same two counts** after allowing integer L-frames
and deletions through n1000, both without a transfer padding assumption and
with +1e−6. Subdivision cannot help these widths because doubling each
already exceeds sqrt(1000). A single verified S13 revert leaves
22.077057106846915, but an actual grid fallback loses far more: worst at n264
would put the score at **22.09107917853048**. Optimizing over subsets with
worst single-grid fallback selects no swaps; current verified gain is zero.
The decimal audit separately evaluates the score differences as
(S13 side minus replacement side)/sqrt(n) and agrees with metric v20.

## Geometry recipe versus importing published poses

- **T-390:** [the author’s issue #1198](https://github.com/jlevy/squares/issues/1198)
  identifies the n299 T-333 ancestor, with the n264 arrangement a smaller
  version of the same design; it reports global LP local moves, random
  restarts and 340-digit contact solves, not a local or global optimality
  proof. [T-390](https://squaremath.org/result/t-390.html) specifically
  describes diagonal mirroring on that route. [T-333](https://squaremath.org/result/t-333.html)
  gives a transferable *method*: assemble thin diagonal slices under
  reflections/translations, let the neighboring contacts change, then
  verify. The n299 donor’s public Kaggle slice lineage runs through Asterios
  Panoras’s compilation and work by prvsiyan, areebbb, jazivxt and
  alexchilton. The [pinned T-390 source license](https://github.com/JoostdeWinter/square-packing/blob/62fed1f/LICENSE)
  is MIT; this is evidence about the downstream repository, not a decision
  about all ancestor data, Kaggle competition terms, or permission to
  import those certificates. We did not open or download the certificate
  files, notebooks, coordinate examples, or external pose displays.
- **T-349 and the Dec 5 batch:** [Daniel’s issue #1135](https://github.com/jlevy/squares/issues/1135)
  describes n234 as a bent-band design analogous to n204, four of the other
  counts as pinwheels, and the reported n271 as a separate continuing
  lineage. An arrangement-family description, rational feasibility
  certificate and numerical KKT evidence are not a complete cold-start
  recipe. The [pinned Daniel repository license](https://github.com/evand/square-packing/blob/e4fa0bc3/LICENSE)
  is MIT. The newly admitted [T-370 packings](https://squaremath.org/result/t-370.html)
  cite GeiserX CC BY 4.0, with an explicit n297 substituted public-Kaggle
  group; again separate from rights or competition approval. These notices
  are provenance evidence only.

## Owned no-fit falsification of a transferable pattern

Predeclared a finite diagonal-mirror composition using only **owned
checksum-pinned S13 n299** at 17.793636991743124…, never n298 target poses.
Both trial widths, 17.77817450 and 17.776881389306, are strictly below the
owned n298 side (the latter adds +1e−6 to the public 12-place ceiling).
Each side of the comparison registers two independent original or
reflected banks from actual wall-vertex events and a bounded phase list.
Rigid registered crops are legal subsets. The union is not a heuristic
row count: only cross-bank conflicts remain, so bipartite maximum matching
and its alternating-path vertex cover give the maximum independent count.
Every registration is checked in a guarded conflict graph and an optimistic
one that drops uncertain edges, with cover-size and matching-size
certificates agreeing for each graph. This is a finite numeric guarded bank
test, not a bound for untested translations, wall choices, continuous joint
fitting or T-390’s deeper rearrangement.

| Two-bank arm, both widths | Exact legal count | Finite optimistic cap | Best individual crop |
|---|---:|---:|---:|
| Same orientation | 278 | 278 | 267 |
| Diagonal reflection | **285** | **285** | 267 |
| Anti-diagonal reflection | 278 | 278 | 267 |

There are 625 exact matching calculations per arm/width, **3,750 total**.
The best diagonal bank at 17.7781745 carries 96 original and 189 reflected
tiles; actual four-route width **17.759154639267457**. It gains seven real
tiles vs the matched original/original arm, but remains 13 short of the
n298 count gate and loses at its own count because n285 already has grid
side 17. The smaller target gives the same count and a distinct legal side
17.759801194614457. An analytically planted 4-tile scaffold into
an available 5-tile reflection passes 5 vs 4 and checks the match/cover
method. The six main witnesses, owned donor shadow and two planted controls
are all independently replayed through decimal, Python float strings,
default pandas and round-trip pandas in pinned v20. Reconstructing the six
saved finalists from just source labels, rigid symmetries and declared
translations agrees from saved bytes. All occupy a diagnostic box only; none
is a score offer.

**Stop:** do not reserve n264 or n298 on a public scalar gap or repeat
this rigid two-bank registration grid. A prospective distinct owned route
would need to recover the 13 missing tiles by adding a third *short diagonal
transition region with mobile neighbors* or otherwise first show a true full
298 below its current own width. The measured seven-tile improvement is useful
calibration, not evidence that the full-count gap is already bridgeable.

## Replay

From the G9 project root with pinned v20 inputs:

    export PYTHONPATH="$PWD:$PWD/../.." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    S=autoresearch/temp8/dotty_1/ultra_recent_upper
    R=autoresearch/temp8/dotty_1/run_1813/baseline/submission_details.csv
    O=/tmp/recent-upper-replay
    mkdir -p "$O"
    python -m autoresearch.temp8.dotty_1.ultra_recent_upper.score submission_13.csv "$R" "$S/scalars.json" "$O/score_receipt.json"
    python -m autoresearch.temp8.dotty_1.ultra_recent_upper.mirror submission_13.csv "$O/mirror_run"
    python -m autoresearch.temp8.dotty_1.ultra_recent_upper.audit "$O" "$R"

Key artifacts: scalars.json, score_receipt.json, mirror_run/mirror_receipt.json,
audit.json, and the guarded physical CSVs. No third-party poses, fitting,
publishing, or Kaggle upload.

Unpack `mirror-evidence.tar.gz` into `autoresearch/temp8` for archived receipt and layouts. Parent regenerated all JSON and exact CSV files byte-for-byte; the elapsed-generation log is informational only.
