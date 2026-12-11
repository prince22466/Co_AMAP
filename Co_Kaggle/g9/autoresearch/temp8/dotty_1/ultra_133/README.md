# n132→133: whole-strand retiling and crossed interface deformation

**No score offer.** Best verified actual 133-square side **12.0002832816932576**, above the **12.0** Submission 13 grid fallback. All stated actual widths pass pinned local v20 with preserved coordinate strings, after a Python float64 round-trip, and after default pandas parsing and resaving. No Kaggle submission.

## Whole-strand architecture

The n132 donor in S13 is side 11.9760483836 and contains 53 tilted tiles. Analyze contacts in each of the coherent core's approximate principal directions. Build a directed close-contact graph and select long diverse strands. Replace *every* center along a selected ten-tile strand with eleven full unit-square poses, equally spaced in arclength along a cubic spline. Bow one direction or the other using a smooth sin² displacement (zero amplitude and slope at the tips), then advect neighboring tile centers and local orientations according to their normal distance. Adjacent axes and tilted domains are independently mobile before the final all-pose release. There is no rigid straight seam, no frozen exterior, and no small-to-large entrant moved through a donor cavity. The matched no-bow control changes the same count and uses the same shrink/integration schedule.

Analytic n10 control: start from four axis corners in a quincunx-sized box plus a five-tile axis L-frame. Retile opposite corner endpoints to create the tenth piece and recover a tilted diagonal center. Verified side 3.707109075485073. This is a geometric recovery with the central bearing seeded, not blind discovery.

- Ten matched principal-strand triples (unbowed, positive, negative). In 7/10, the better of the two bowed strands beat its unbowed counterpart. Best unbowed 12.015518958751445, best positive 12.031632757441512, best negative **12.000779813664492**. Numerical medians 12.1700/12.1276/12.1091, respectively.
- Separating centers by unit Euclidean distance is necessary for nonoverlapping unit squares (the squares contain disks of radius 1/2). Thus eleven centers on a fixed arc require length at least 10. Only ten of the 30 seeded arcs pass that necessary geometric screen; the best negative-bow arc is 10.40163 long, with minimum chord 1.02499. This does not imply adjacent tiles fit their actual angular supports or leave room in both outer domains. The optimizer subsequently moves the arc, so its initial length is diagnostic, not a proof of infeasibility for the released run.

## Crossed continuation

The best strand layout still has six near-axis 12-tile rails. Conditional separating-axis span lower bound 11.99973595 under simultaneous ±0.004 perturbations in center coordinates and angles, excluding the 11.992 neighborhood only. The aggregate tilt constraint is no longer the obvious obstacle in this layout (42/133 tilt above 0.1° and mean folded tilt 5.58°; analytic necessary values at 11.992 are at least seven non-axis tiles and mean 0.953° using the unit-spaced version).

Try simultaneous two-direction curved displacement fields with local polar rotation and a wall-tapered envelope vs matched, equal-RMS displacement in only one direction. After both seeded arms, release all unit-square poses. Twelve matched pairs; best crossed width **12.000283281693257**, best single-direction 12.000334998073276 (row), and direct polish of the unwarped original 12.000479771303766. Crossed improves over paired single-direction in 6/12. All 24 retain a chain whose local span bound excludes 11.992. The tested starts do not support another search along the same paths; not a general impossibility proof.

## Reproduce

From `Co_Kaggle/g9`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
B=autoresearch/temp8/dotty_1
M=autoresearch.temp8.dotty_1.ultra_133
g++ -O3 -march=native -shared -fPIC "$B/ultra_56/sized.cc" -o "$B/ultra_56/sized.so"
python -m "$M.strand" --baseline submissions/submission_13.csv --out replay_133_probe --strands 10
python -m "$M.cross" --input replay_133_probe/best133_bow_negative.csv --out replay_133_cross
```

Receipts: `probe/receipt.json` and `cross/receipt.json`. Final exact bytes `cross/best133_cross.csv` SHA256 `098cfc728d096bf3a913c24a2b8d5c8917468b8b52fe4be547a68a94fbbf7317`. Positive control `probe/control10.csv` SHA256 `cb8a9c8c28c816871900816af9957e06319ad90106dafdcb53ecaf62d9f5f325`. None of the CSVs is a Kaggle submission.

