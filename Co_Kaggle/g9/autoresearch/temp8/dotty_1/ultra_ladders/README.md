# Unequal stepped ladders: pinwheel aspect frontier and mobile interface

**No score offer.** Predeclared strict gates used the pinned S13 groups: n18 side **4.8228756555322985**, n19 side **4.885618083164129**; test at those sides minus 1e−6. S13 placement data is not used to initialize any new geometry. No external coordinate imports or Kaggle upload.

## Geometric construction
Each sparse 9-square ladder uses one 5-square pinwheel near an end and two independently sliding 2-square banks at the other end. In the opposing ladder the big pinwheel is at the other end, so the intended interface puts each bulky end next to a narrower bank. Unlike a side-by-side rectangle graft, the envelopes can overlap, both modules are aspect-adjusted independently, and the continuous released arm can choose separating faces and positions for every tile within its declared window.

For a pinwheel of width W and rotated center at bearing t∈(0,45°], let c=cos(t), s=sin(t), a=(W−1)/2, b=(H−1)/2, and h=(1+c+s)/2. With the four corner squares axis-aligned and the center tile centered, the two tilted directions suffice when ca+sb≥h and sa+cb≥h. This gives an explicit aspect frontier H≥1+2·max((h−ca)/s,(h−sa)/c). At 45° it reduces to W+H≥4+√2, using these separating faces; 2e−7 guards are added for decimal witnesses. It is not a packing optimum over all contacts. A non-square 5-pinwheel extended by four squares is a positive control for the geometry; the independent 6-square complementary L-trio zipper fills a true 3×2 despite overlapping 2×2 hulls. Both the exact bank model and aspect solver recover legal controls.

## Bounded comparisons
* For **each** strict gate: 169 continuous relative translations of the 13 guarded analytic shapes against one another, no rigid witness. 42 explicit mobile bank models (loose, countertilted, crossed-bank bearings) also miss, all numerically infeasible in their finite labelled bearing and coordinate windows. Not a proof about arbitrary center/angle arrangements or exact rational infeasibility.
* Broader pose windows with an explicit side objective and genuinely unequal bearings/shapes: 32 n18 cases, 18 verified endpoints. Best **4.9113979097**, worse than S13. No such legal n18 base fits even the n19 gate, so the direct frozen entrant stage is not reached. Twenty-five selected single-door removals from the best distinct n18 parents yield best n17 **4.7071068153** vs S13 **4.6755300936**.
* A truly different small comparator uses a five-tile pinwheel against a six-tile outer L-step with independently mobile rails. All 16 finite models miss the real n11 strict gate; best relaxed **4.0000000300** vs **3.8770835900**. This is a true own-count test, not a result scored at an easier dimension.
* Equal-area aspect excursions: from four distinct n17 and four distinct n18 constructed layouts, compare square-only contraction against positive and negative transient aspect ratios (24 matched arms). At each geometric scale use the same max optimizer steps, same area, and same final target square. Full tile angles and positions are free during the continuations. The exact final best n18 square-only **4.8944620710** beats the best excursion **4.8946304282**, and both lose to S13. Excursions do not improve the starting n17 pack. This is a method/basin result, not a guarantee of nonlinear optimality.

Every reported width is the max across decimal-direct, repr(float), and pandas-reserialized pinned v20 group routes, not soft overlap or MIP objective. Independent replay in audit.json verifies saved raw and polished decimal coordinates. Time-limited MILPs do not prove their minima. Keep the positive and actual legal controls but retire these tested ladder configurations.

## Replay from `Co_Kaggle/g9`

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p ladders_run
python -m autoresearch.temp8.dotty_1.ultra_ladders.ladders ladders_run/receipt.json --time .55 --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_ladders.minsize ladders_run/minsize.json --time 1.6 --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_ladders.smallstep ladders_run/smallstep.json --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_ladders.aspect ladders_run/minsize.json ladders_run/aspect.json
python -m autoresearch.temp8.dotty_1.ultra_ladders.audit ladders_run --baseline submissions/submission_13.csv
```

Compact summaries omit coordinate arrays; full receipts are generated on replay. Time-capped optimization can return different incumbents on changed binaries. The checked-in audit and saved witness CSVs record the tested results.
