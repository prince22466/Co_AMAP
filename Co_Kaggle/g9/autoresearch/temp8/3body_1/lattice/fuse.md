# Exact selection from two generated bearings

Generate independently phased row lattices throughout the full box.
Reflect the second bank, or replace it with an axis-parallel grid.
Each bank is independently legal. Cross-bank pair collisions are
therefore a bipartite graph: maximum matching gives maximum independent
set size, and alternating paths recover selected squares. There is no
fixed seam, fixed exterior, donor CSV in the generator, or overlapping
square in a verified witness. This differs from earlier finite S13
donor recombination: both sides of the graph are generated, not cropped
from incumbent shapes.

| Side | Pairings | Pairings beating both parents | Best total | Parent-to-mix gain in any pair |
| ---: | ---: | ---: | ---: | ---: |
| 15.96288 | 2,112 | 143 | 236 | 7 |
| 15.9828358 | 2,021 | 132 | 236 | 8 |
| 17.9844 | 2,112 | 157 | 302 | 9 |

At 17.9844, an exact witness has 180 tiles from one bearing and 122
from the other, matching but not beating the straight-row bound. The
corresponding S13 sizes 236 and 302 already fit at approximately
15.86193 and 17.87001, respectively. Fifty finite graphs were checked
against brute force in both graph orientations. The constructed control
and all six best witnesses pass all three pinned v20 routes. The
maximum applies to each fixed placement pool, not all possible mixed
layouts. No submission offer.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 python lattice/fuse.py lattice/fuse_receipt.json
