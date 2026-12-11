# Temp 8: independent reconstruction of the current 28-square geometry

Start from an analytic 4×4 diagonal core plus four axis-aligned corner trios. Allow independent orbits, then release quarter-turn to half-turn to free poses. No archive coordinates enter the construction or search. The best release beat the older gate 5.8248429128 at 5.8245013122107605. Contact-aware refinement reached **5.8244447060965848**, verified along three local v20 parser routes. This is within 8.95e-8 of S13's 5.8244446166740644, not a shorter side.

Independent alignment against the untouched S13 file (only after optimization, matching under dihedral transforms) found 6.34e-8 maximum center difference and 5.54e-9 radians maximum angle difference. Thus this independently recovered the incumbent topology: one quartet migrates out of the diamond into the corners and the remaining 12 tilted tiles rotate coherently. It is not a new portfolio offer.

Applying the original construction to 40 squares yields a verified 6.8284272413 analytic scaffold, slightly longer than S13's 6.8284271247. Across 40 release attempts, 32 had feasible LP repairs and the best was 6.8284540818, worse than its scaffold. The separate nested-shell matching pilot gave no improvement in 960 finite matching solves. **No S13 gain or Kaggle upload.**

From g9, with g++/SciPy/NumPy/pandas, run:

    g++ -O3 -std=c++17 -shared -fPIC autoresearch/temp8/dotty_1/ultra_math/orbit.cc -o autoresearch/temp8/dotty_1/ultra_math/shells.so
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.ultra_math.orbit28
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.ultra_math.transfer

The decimal witness fixtures are for research reproduction, not submission replacements.
