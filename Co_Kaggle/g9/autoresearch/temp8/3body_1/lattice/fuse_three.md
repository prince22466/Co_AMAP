# Add a third independent bearing

Start from the best exact two-bank combinations at sub-16 and sub-18.
Generate eight independent third banks per box by crossing four bearings
and two phases. With three banks the conflict graph need not be bipartite.
Solve a finite integer occupancy problem with all cross-bank conflict
edges plus triangle clique cuts. Keep the known two-bank capacity as
the matched comparison. A three-way collision control verifies the
clique cut and the recovered four-tile witness in all pinned v20 routes.

Each solver run has a four-second limit. A status of 1 is not an
infeasibility claim; use the solver's integer upper bound only for that
particular generated pool. Candidate layouts which tie or beat the pair
are scored via all three pinned v20 routes. The model admits no movable
positions, and says nothing about a pool not tested.

All 16 integer bounds close: 236 in each sub-16 pool and 302 in each
sub-18 pool, equal to their two-bank controls. All returned layouts pass
all three v20 parser routes. The solver returned no third-bank square
in any solution; ties are not a proof that every optimum leaves it out.
Do not add more generated banks to these specific parent placements.
No candidate or score change.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 python lattice/fuse_three.py lattice/fuse_receipt.json lattice/fuse_three_receipt.json
