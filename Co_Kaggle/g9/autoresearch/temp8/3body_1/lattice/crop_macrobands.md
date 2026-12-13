# Can large band constructions donate useful local crops?

Earlier oversized donors were subdivisions of actual S13 layouts.
This test instead generates genuinely larger mixed-bearing bands
with an axis-aligned core, motivated by the proven 2,458-in-49.9752
scale control from [Karimi's preprint](https://www.preprints.org/manuscript/202610.2669).
The large layout has a better count than its own plain grid. The
question is whether its local patches keep that advantage below
the sizes where the overall construction starts working well.
No external coordinate file is used.

Generate 19 donors with 1,211–3,082 unit squares. For each of six
sampled rotations, the existing C++ window scanner maximizes the
number of *whole* tiles in each of seven target boxes. The maximum
at the 190/219/318 research boxes is 178/206/302; at the S13
696/738/794/801 boxes, it is 676/729/784/784. All seven maximizing
layouts and the known scale control pass three pinned v20 routes.
None reaches its target count. The scanner optimizes placement
of each fixed window, not all orientations or any deformed crop.

Reproduce with prior lattice and slabs module paths and the window
scanner described in slabs/README.md:

    OPENBLAS_NUM_THREADS=1 python lattice/crop_macrobands.py s13.csv slabs/window lattice/crop_macrobands_run

This closes the tested asymmetric large-band donor lane, not all
constructive methods at large scale. No offer or score change.
