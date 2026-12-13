# Oblique Bravais centers with independently oriented unit tiles

Give tile centers two lattice vectors proportional to (1,−a) and
(b,1), with a,b≥0 in tile coordinates, then rotate the entire
pattern relative to the box. For any nonzero integer combination
(m,n), one coordinate has absolute value at least one: if m and n
have the same sign use the first coordinate, if they have opposite
signs use the second, and aligned cases are immediate. A small
pitch dilation protects exact transport.

For each sampled basis, optimize all translations by wall events.
Every origin has a representative in a fundamental parallelogram.
Search its containing rectangle, allowing the left/bottom sliding
walls to reach either a point event or the far side of the origin
domain without losing a tile. The matrix of event-pair counts
enables comparison with orthogonal centers and single-axis shear
without using a coarser phase grid. Two exact nine-tile controls
test orthogonal and genuinely skewed bases.

This search is continuous only in translation for the tested bases.
It is not a bound for untested bases, non-Bravais patterns, or
mixed tile bearings. No external geometries are used.

| Side | Two-sided shear | Single-axis shear | Orthogonal | S13 donor count |
| ---: | ---: | ---: | ---: | ---: |
| 13.9920 | 178 | 178 | 169 | 182 |
| 14.9900 | 205 | 206 | 200 | 210 |
| 17.9844 | 299 | 301 | 289 | 307 |

All nine maximizing witnesses pass pinned v20 via all three parsers.
There are 33,495 sampled bases per side and no tested advantage
for two-sided shear over one-axis shear. Do not expand this family
at these sizes. No submission offer.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 python lattice/skew.py lattice/skew_receipt.json
