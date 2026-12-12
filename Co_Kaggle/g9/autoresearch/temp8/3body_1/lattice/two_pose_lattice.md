# Contact-saturated two-bearing checkerboard

Alternate tile bearings +θ and −θ on a skew, optionally anisotropic
center lattice. For each tested basis choose the smallest uniform
pitch scale satisfying the SAT disjunction at each nonzero neighbor
offset, accounting for both parities. The smallest singular value
check makes offsets beyond the finite neighborhood automatically
too far apart to overlap. A tiny pitch guard handles serialization.
A signed orientation split has a density penalty even at its best
contact pitch.

For each generated lattice, enumerate all crop translation events
within a rectangle covering the two-color period. This searches
placement continuously for the given sampled basis, rather than a
coarse phase grid. The one-bearing control uses the same generation
and crop logic. The 3-by-3 control checks the independently derived
orthogonal pitch cos(θ)+sin(θ) and the nine tiles pass all three v20
routes.

| Side | Alternating bearings | Shared bearing, same sample grid | Intact S13 donor |
| ---: | ---: | ---: | ---: |
| 13.9920 | 169 | 169 | 182 |
| 14.9900 | 196 | 200 | 210 |
| 17.9844 | 289 | 291 | 307 |

3,240 valid sampled bases per side. All maxima are certified under
all three pinned parsers. The best alternating amplitudes are the
smallest nonzero angle tested; broadening this checkerboard search
has no supporting result. This is separate from the earlier
single-orientation Bravais test and does not bound independently
deformed or multi-tile periodic cells. No offer or score change.

    OPENBLAS_NUM_THREADS=1 python lattice/two_pose_lattice.py lattice/two_pose_lattice_receipt.json
