# n318 second checkpoint: macroscopic, interleaved two-donor retile

Question: can the two independent in-house dense n307 and n308 layouts supply a whole sector to each other, interleaving around the joint, rather than trying to insert at local seams? n307's off-axis squares occupy separate lobes; n308 has a long oblique cross. Use both orderings. Same-donor replacements are the equal-schedule control.

**Gate set before scan:** require at least 318 in the generous guarded mixed-bank relaxation and credibly connected macroscopic material before attempting any continuous fit. Otherwise close this graft family. The lower strict-width test is 17.9844 (stretch), and the other 17.999999 (a check just below 18). No external or n318 coordinates, no altered tile dimensions.

## Geometry

Use only the literal pinned S13 n307/n308 rows as parents. Center each by its bounding-box midpoint. For each host offset (center or one of four 0.015 axis shifts), augment the other parent's eight D4 orientations by 11 rotations (0 and signed .015, .0375, .083, .18, .34 radians), translations on a 25×25 regular net, and additional near-axis center coincidences in the same range (deduplicated to 1/160 per coordinate). Host fit is never optimized. Both arms use the same generator, although pose-induced coincidence counts differ. Discard out-of-box poses with a 3e-8 outward guard.

The two in-layer sets are already nonoverlapping. Between the two layers, any matched pair of positively overlapping unit squares costs at least one endpoint, and the pairs in the matching are disjoint. The maximum bipartite matching therefore gives a cardinality upper bound for **all** mixed selections at that registration. By the matching/minimum-vertex-cover identity it is the exact independent-set cardinality for the guarded conflict graph. Disk and SAT shortcuts only omit uncertain incompatibilities. This is a finite registration-bank result, not a bound for untested motion, connectedness assumptions or new pose families.

For a separate physical branch, sweep eight straight macro-sector directions. Keep a prefix of graft pieces, dropping conflicting old pieces only (nonconflicting host material can penetrate the seam). Require at least 40 grafted, 40 removed, and 55 remaining host pieces: this is not a single-hole exchange. Any prefix's cardinality is bounded by the unrestricted calculation, which safely prunes some sweeps. Report actual component sizes at 1.58 center separation, not a claim that every sector forms a rigid contact component.

An independent planted cross case contains 220 and 168 units in two incomplete 16-by-16 grids. Replacing the complete eight-column sector grafts 128 and evicts 92, yielding all 256 units where the voids really are complementary. This is a pipeline sanity check, not evidence that the actual donor architectures should work.

A Python SAT implementation with SciPy's independent matching certifies all shortlisted graph cardinalities, and checks all eight macro-sector cuts at the reported best registrations. The pinned v20 verifier audits original decimal output, Python float repr, pandas round-trip parse/save, and pandas default parse/save. If needed, a tiny position-only expansion hardens a selected witness. Exact side can differ from nominal width, and only the former counts.

## Reproduce

From the G9 project root (where the pinned `submission_13.csv` is available):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -Wignore -m autoresearch.temp8.dotty_1.target318_region.retile \
  submission_13.csv target318_region_replay
```

Dependency: NumPy/SciPy/pandas, pinned v20 pipeline and GNU C++ with OpenMP. The scanner explicitly uses two threads. The register, compact receipt, and candidate CSVs (diagnostic counts, not score offers) go in the chosen output directory.

## Result

At 17.9844 the guarded interleaving bound maxed out at 307 (same-source
control also 307); the best connected sector actually retained 304
(262 host + 42 graft, evicting 45). At 17.999999 interleaving maxed out at
308 (control 308); the best connected sector retained 306
(264 + 42, evicting 44). The official local verifier accepted all eight
diagnostic finalists through four parser routes. The two real connected
sectors measured 17.97923180934557 and 17.99555489714690 respectively.
There were 2,843,150 registered configurations across both arms and both
widths. No fitted follow-on was justified; no score gain.

The archived finalist CSVs in this branch are gzip compressed; regenerate
exact bytes using the command above or decompress each archive. The
synthetic pipeline control is recorded in the receipt, not a G9 candidate.
