# n92: equal-area interior shear homotopy on owned n90

**No score offer.** First predeclared gate was a legal n91 below 10. Best n91 is 10.085215883784194 after ordinary true-square compression; n92 search was not opened. No outside coordinates or publishing.

## Mechanism and matched result

Use five spatially distinct inlets in the exact n90 material. The largest sampled locally optimized frozen inlet admits a square of side about 0.691; it is a seed, not a rigorous upper cap. During growth, every old tile remains unit area: in local oriented basis `u,v` its temporary parallelogram generators are `u, v+γu`, so their determinant is always one, unlike aspect scaling or box dilation. An opposing four-lobed spatial field focuses signed shear near each inlet and the non-upright network; the ordinary-square control uses γ=0, and a second control shuffles γ within the upright and tilted groups independently to preserve their shear histograms but break spatial coordination. All arms use the same inlet, wall width, entrant grow-to-unit schedule, and iteration budgets. Every old and new tile is an ordinary unit square by the final stage. Intermediate optimizer snapshots are not guaranteed overlap-free, so this is not a continuous valid motion proof.

| Pre-polish arm | Best fully verified n91 width | Median new near-contact edges |
|---|---:|---:|
| Ordinary squares | 10.092493267447326 | 9 |
| Coordinated shear | 10.08920613346676 | 12 |
| Shuffled shear | 10.091998775762272 | 8 |

Coordinated beat ordinary squares in 5/5 matched cases. However, after 28 accepted true-square angle/center compression steps for each arm's best, the smallest width was **10.085215883784194** from shuffled shear, then 10.085879172541473 from coherent and 10.089307322664826 from plain. The geometric near-contact measure is not a proof of an exact four-tile topological transition. None of these improve the n91 10.0 grid, and the pre-polish advantage over shuffled is not persistent.

The blind leave-one-out material control removes one of two selected real n90 squares before finding an inlet, without seeding its original position or angle. Five out of six arms recovered a legal n90 below 10 (ordinary and coherent 2/2 each; shuffled 1/2), but did not improve S13's own n90. An independent two-cavity trial on owned n89 tried four widely separated paired inlets with the same three matched arms. Best exact n91 there was 10.34373675767532, worse than growth from n90. Neither branch found real sub-10 count feasibility.

## Verification and replay

Final scored artifacts use only unit-square coordinates and were verified in pinned v20 through direct CSV, Python float strings, pandas default parse/resave and pandas float-round-trip, with independent physical wall and SAT checks. Independent polygon clipping tests compare native signed overlap classification against 192 random convex polygons, and numerical gradient checks perturb independently mixed angles/positions. Width-lowering square separation and LP repair may make a true witness wider than the target; the actual verified width, not the optimizer's fixed test box, is what was compared.

From the G9 project root:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n92-shear
    python -m autoresearch.temp8.dotty_1.ultra_92_shear.shear "$R/run"
    python -m autoresearch.temp8.dotty_1.ultra_92_shear.paired "$R/run" "$R/paired"
    python -m autoresearch.temp8.dotty_1.ultra_92_shear.receipt "$R/run" "$R/paired"

Pinned owned S13 and v20, C++17 compiler, NumPy/SciPy/pandas, shared square contact-slope and four-parser utilities are required. JSON reports, independent receipt and chosen CSV fixtures are reproducible; generated shared libraries are not release artifacts. Stop this family unless a materially different contact architecture removes the remaining 0.0852 width gap.
