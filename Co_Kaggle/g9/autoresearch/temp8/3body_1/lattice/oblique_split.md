# Oblique seam with independent bearings and row phases

Divide the square with one straight, non-axis-aligned seam. On each
side use a separate tile orientation and a separate row phase.
For fixed orientation, phase and seam, intersect each row with the
five wall halfspaces inset by the unit tile's projected half-width.
The remaining longitudinal interval gives its exact constructive
count. Boundaries are separated by a small guard, so separately
generated sides can be assembled without a sampled collision filter.

This is not an axis-aligned guillotine of rigid rectangles, an
overlapping two-bank selection, or the two perpendicular bands.
The matched shared-bearing arm receives the same seams and
independently selected row phases on each side.

| Box side | Independent bearings | Shared bearing | No seam | S13 donor |
| ---: | ---: | ---: | ---: | ---: |
| 13.9920 | 178 | 178 | 179 | 182 |
| 14.9900 | 204 | 204 | 206 | 210 |
| 17.9844 | 300 | 299 | 302 | 307 |

272 seams per side, 73 bearings, 24 phases. At 17.9844 mixing
bearings across the seam gains one versus the matched seam
comparator, but loses two versus no seam and seven versus the
intact S13 donor. All result witnesses and a nine-tile control
with a genuinely clipping diagonal wall pass all three v20
routes. No candidate. These are sampled seams and bearings; the
result does not bound staggered/interlocking interfaces.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 python lattice/oblique_split.py lattice/oblique_split_receipt.json
