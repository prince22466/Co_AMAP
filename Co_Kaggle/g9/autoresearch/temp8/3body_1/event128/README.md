# Sealed replay

`evidence.tar.gz` (140391 bytes), SHA-256 `af0384ccf73b5894f0635e540fe0c01af1f103d01b7b6eec34542dec05d53606`.

```sh
sha256sum evidence.tar.gz
tar -xzf evidence.tar.gz
cd sealed
sh check.sh /path/to/local_replay
```

The archive contains the unchanged source README and manifest. Replace `/path/to/local_replay` with the checkout containing the pinned `autoresearch/common/metric_v20.py`.

---

# n128: changing the contact at a row end did not close the box

**Zero of 64 candidate states passed the hard geometry gate.** Both
generated starting layouts do pass local v20. They are wider than the
pinned scalar 11.825091968213698, not new submissions. Board freeze:
`09d3a453ec71edaf659bd4ddffdbfbcd1dbd2ee8`. No incumbent poses,
other counts, downstream lifts or submissions.

## Reproduce the checks without rerunning the optimization

From this directory run `sh check.sh ../../../local_replay` using the pinned
v20 evaluator, NumPy 2.3.5 and pandas 2.2.3. The original worker used
SciPy 1.17.0. The checker verifies the file hashes and regenerates
the two prechecks and all 16 shared starting arrays, binding both arms
to the identical starts by their little-endian float64 hashes. It reads
the 64 unscaled raw and LP coordinate arrays from `states.npz` without
pickle, verifies trust boxes, retained cells, LP angle invariance and
repair budgets, and recomputes all endpoint decisions. It does not fit.
The archived `worker.py` is the frozen optimizer and refuses to replace
the historical controls.

## Two exact physical starting layouts

Use d=1/√2, W₀=9+4d, U=(x+y−W₀)d, V=(y−x)d. The corner banks
are ordinary T3 (SW, NE) and T8 (NW, SE) staircases: unit cells with
integer corner offsets p,q≥0, p+q<k. They contain 12+72 units.
The 44 remaining squares have axes U,V, centers
(i+δⱼ,j−1.5) for i=−5…5, j=0…3. Use δ=0 or (−a,−a,+a,+a),
a=5d−3.5≈.035534. Adjacent rows have disjoint interiors. The panel
lies in |V|≤2=(W₀−9)d, |U|≤5.5+a=(W₀−4)d, so it clears all banks.
It also clears all walls because (5.5+a+2)√2<W₀. The opposite T8
teeth at U=±5d now meet boundaries of two panel cells instead of
the original single cell on the respective shifted faces. The shift
adds a possible neighbor; it does not by itself release an old path.

Before search both layouts passed the unscaled geometric precheck.
Scaling centers (not sides) by 1+3e−8 and formatting with .17g gave
worst exact-decimal parser span **11.828427449599004** in both cases.
The receipt's binary64 rendering is 11.828427449599005. Literal,
pandas round_trip and pandas default routes all report 128 accepted
with independent minimum corner-projection gap above 2.99999e−8.
See `controls.json`.

## Fixed-budget paired pilot

* Target width 11.817999 before the same center guard, final maximum
  11.818. Only a three-parser legal n128 with at least .000626 direct
  gain could pass. The unguarded decrease sought from W₀ was
  .01042812474619, not an observed decrease.
* Release the 44 panel cells and 22 foremost bank teeth. Their x and y
  stay within ±.53 of unsheared target coordinates, yaw within ±.52 rad.
  The other 62 stay fixed in target mounts. For tooth coordinate
  t=(2j−7)d, j=0…7, the control preserves a chain from the SE tooth
  through the four original cells in column round(t) to the NW tooth.
  On these 40 links use the signed +V normal of the lower panel cell
  (the upper cell on the first link), recomputed after rotation. All
  other pairs in the control and all pairs in the treatment choose
  the largest of the four true absolute SAT gaps. A changed link would
  count only for an accepted layout, with signed gap below −1e−7
  and a >1e−7 width win or no accepted control. Negative old-link gaps
  on overlapping endpoints are **not** evidence of successful switches.
* Starts alternate unshifted and shifted. First two have no jitter;
  subsequent pairs share PCG64(128) draws, independent uniforms in ±1
  times (.09,.09,.07) for 2–7, (.25,.25,.21) for 8–15. Each trial
  used one L-BFGS-B call (≤400 iterations, ≤500 evaluations) on squared
  negative live clearances with 2e−9 desired margin. The best evaluated
  state was retained. A fixed-angle max-min LP on chosen faces with
  ≤.08 extra center movement inside the original bounds followed once,
  ≤1,500 iterations. Center pairs omitted from optimization stay separated
  because 3−2√2·.53>√2; verification uses **all** 8,128 pairs.
* Both arms ran all 16 starts and all 16 LPs. Control used 7,513
  evaluations; treatment 7,411. All LP calls completed successfully,
  but none returned nonnegative optimum slack. Single thread, 11.35
  process CPU seconds (2.05 precheck/setup, 4.21 control, 3.55 treatment,
  1.52 postcheck) and 11.32 elapsed, within 10+35+35+10 CPU and 180
  elapsed caps. See `time.json`, `log.json` and `transcript.txt`.

## What the failed margins mean

Independent vertex projections, after .17g serialization of the guarded
state, use all walls and all four pair axes. The table gives the best
minimum of the wall and pair gaps in **unit-square side lengths**,
not a width or score. Values below zero indicate actual violations.

| Arm | Best raw hard margin | Best repaired hard margin | Fewest overlapping pairs across all states |
|---|---:|---:|---:|
| Fixed neighbors | −.0023590721 | −.0018844024 | 91 |
| Free SAT choice | −.0023630572 | −.0018840349 | 89 |

Both best repairs came from start 0 and still had 194 and 184 negative
pairs, respectively. All trial states failed before the parser stage:
the requirement was pair gaps ≥1e−9 and nonnegative wall gaps, then all
three parser passes. No score, accepted compaction, or method credit;
not a general n128 impossibility result.
