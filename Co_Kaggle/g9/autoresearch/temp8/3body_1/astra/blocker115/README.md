# Five blocked fan rows at n=115: 17 tiles can move, but not become 18

**No score offer.** From the original 101-tile deep-fan seed in side 10.98, independently optimized five-row releases both top out at **101**, the same count as the unchanged seed. S13 already places 109 in this box. The finite result applies to the two tested row groups, fixed outside poses and discrete rail options, not all five-row neighborhoods or general square packing.

## Why these five

For every row state/length that could increase that row’s count, check which *currently occupied* rows conflict with its prefix. Changing the growing row and each such blocker is necessary. For example, extending bank A row −5 to six squares in one permitted state requires releasing **all** of A(−5,−4,−3) and B(−4,−3): growth from A−5 alone collides with tiles in the other four. The defect is a real multirow junction, not a random jiggle.

There were 939 entries with blocker stars of size 2–5, giving 150 distinct nontrivial release stars. We padded connected stars to five rows using the blocker graph. Of 5,396 resulting connected sets, 5,000 touched both banks and contained at least two initially long (≥4) rows. We shortlisted the top 160 by independent per-row capacity, then ranked by best plausible growth and blocker repairs *before* checking how those repairs collide with each other. This is a selection heuristic, not exhaustive optimality over the 5,396 sets. The selected set has 84 fixed tiles and capacities totaling 28 for the freed rows when checked individually, versus 17 originally. That optimistic +11 was a reason to test it, not evidence that 112 would fit.

The random arm uses a fixed random seed and one of six **other** connected candidate groups matching the selected group on total size, A/B row counts, number of initially long and occupied rows, and starting population (17). Both arms get the same exact search, not unequal time-limited budgets.

| Arm | Five rows (bank, signed row index) | Starting counts | Exact maximum for 5 rows | Full count |
|---|---|---|---:|---:|
| Blocker-targeted | A−5,A−4,A−3,B−4,B−3 | 1,5,7,1,3 | 17 | 101 |
| Random matched | A−5,A−4,A−2,B0,B2 | 1,5,7,3,1 | 17 | 101 |

## How we know it stopped

Keep all unchanged tiles. Enumerate every remaining allowed bearing/root/phase and prefix length on the five released rows; an empty row is allowed. Form exact finite compatibility masks for these pairs using the state model’s 3e−6 geometric separation clearance. This deliberately drops the bank-connectivity and minimum-per-bank rules: a maximum in this larger class is still an upper for the original class. Search by integer bitmasks, pruning only when no remaining length sum can beat the current incumbent. The targeted arm had **53/84/56/57/36** states per row and needed 3,469 branch-and-bound nodes. The matched arm had 16/32/14/6/3 and needed 78.

The second implementation builds states directly from the poses, without the first solver's cached conflict-depth model. It calculates all four face-projection margins per physical tile pair, enumerates compatible row-pair options and joins them against internally compatible triples via bit masks. It checked 3,074 admissible pair configurations and 38,680 compatible-with-some-pair triples on the targeted arm; it gives the same answer. Conflict membership uses floating geometry plus the explicit clearance, whereas the optimization over the resulting finite choices is exhaustive.

**Where the apparent gain went:** forcing each selected row (+1 or more relative to its starting length) in turn gives full-layout maxima of **101, 101, impossible, 101, 99**. Three can grow only by taking capacity from another row; the original seven-tile row cannot grow with those 84 poses fixed. Making the last row grow costs at least three tiles in the other rows, for a net loss of at least two. This is why the optimistic +11 does not produce even +1.

**Positive control:** three train groups initially provide three squares. Extending the first train requires the second group to move into the third group's old position; the third then shifts into a vacancy. Releasing any single group or any pair still tops out at 3; releasing all three yields **4** with mixed bearings, accepted by decimal, round-trip and default v20. Both brute enumeration and the production branch-and-bound reproduce the 3/4 distinction. This is a mechanism test, not a four-square competition improvement.

No full-state search was started: the mechanism passed its control but did not transfer to a single real count gain. Both reported real maximizers are the existing 101-square layout, not new geometries; all three v20 parser routes accept it at side 10.979994. S13 already fits 101 in 10.53553390593.

## Replay

Set PYTHONPATH to the project’s pinned evaluator parent and existing seam, analytic, interlace, lattice and growth utility directories. Use OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. In a scratch copy (scripts write local receipts):

    python search.py
    python verify_opt.py

The small start_rows.json and generator.py reconstruct the fixed seed, row states and options from this project, without downloading any poses. receipt.json documents selection and exact maxima; independent.json contains the separate geometric replay and forced-growth ceilings; toy.json contains all subset controls. Pose CSVs are x,y,angle_radians. No external tile coordinates, Kaggle submission or remote writes.

Independent replay matched both exact finite optimizers and all forced-growth ceilings.
