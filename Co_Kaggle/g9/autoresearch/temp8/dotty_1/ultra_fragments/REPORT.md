# Four-fragment carrier, rigid endpoint only

**Calibration only. No S13 improvement and no production target.**
Temporarily replace one moving unit square by four permanently distinct
half-side squares whose total area is one. Later bring their angles and
centers together, merge into a true unit square, and apply the same
rigid finishing stages as the intact and temporary single-porter
controls. Numerical intermediate states can overlap. They aren't
physical packing candidates, and the arms match optimization stages
and iteration caps, not identical arithmetic work per iteration.

The planted two-slit wall has maximum free interval **0.649999** at
its center line. If an intact square's center crosses the line, its
unit-diameter inscribed disk needs a free interval of length one, at
any bearing. Four half-side squares instead pass in 12 axis-aligned
sweeps and tile the destination unit square exactly. The move check
has no overlap in rational arithmetic and allows boundary contact.
The planted intact initial and reassembled final layouts both pass
pinned v20; this is a split-state mechanism, not a path for an intact
square.

| Cold gate | Intact | Single porter | Four fragments |
|---|---:|---:|---:|
| n5 <2.765 | 0/10 | 0/10 | 0/10 |
| n10 <3.745 | 1/10 | 0/10 | 1/10 |

The n10 pass comes from the same seed in both arms. Best exact
fragment result **3.7313805548937875** improves that seed over intact
**3.7449738705145816**, but not over S13 **3.7071067811865476**.
Premerge fragment centers on the passing trial are within 2.4e-8 of a
rigid square subdivision; the final reported width is measured on the
verified unit-square result. In other trials premerge residuals can
exceed 0.015, so projection and repair are not universally trivial.

The 82 generated physical CSVs pass original decimal, Python float,
pandas default-resave, and pandas round-trip-resave gates. Clean
replay reproduced every CSV and both receipts byte-for-byte; only
representative witnesses are retained in the draft.

From `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=autoresearch.temp8.dotty_1.ultra_fragments
P=autoresearch/temp8/dotty_1/ultra_fragments
python -m "$D.fragments" fragment_replay
python -m "$D.fragments" fragment_replay --audit-only
python "$P/fragment_plant_audit.py" fragment_replay/receipt.json
gzip -dc "$P/verified/receipt.json.gz" | cmp fragment_replay/receipt.json -
```
