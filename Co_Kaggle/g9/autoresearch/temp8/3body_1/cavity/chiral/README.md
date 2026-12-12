# n506: does a contact prior shared across mirror-image tilted grains help?

**It predicts contacts, but it does not solve the frame.** On two matched n506 seeds, adding mirror-canonicalized oblique relationships to the axial prior made the first result **0.00090452 wider** and the second **0.00018216 narrower** than axial-only. Best actual side **22.96907606877183**, versus S13 **22.94817174055337** (+0.02090433). No upload or score offer.

| After full-angle/center polish | Axial-only | Axial + oblique |
|---|---:|---:|
| Clean start: verified side | **22.96912703404325** | 22.97003155287033 |
| Perturbed start: verified side | 22.96925823178807 | **22.96907606877183** |
| Oblique pairs physically tight at 1e−5, clean | **120/123** | 119/123 |
| Oblique pairs physically tight at 1e−5, perturbed | **117/124** | 115/124 |

The added prior concerned **zero pairs incident on the newly generated 43-tile frame** in either start. Axial-only already placed nearly every predicted oblique contact correctly on the preserved *symbolic* core. The majority-vote relation is not evidence that forcing those edges improves width.

## Preflight, before any target fit

- Count 638 had a promising old scalar gap (~0.00825), but its lower sources (542, 589) had only **3** mutually supported oblique bins at the preset 77% threshold. Cross-source positive predictive rates were 91.5% and 96.6%; that does not waive the minimum-four-bin rule. n540 with lower 452/495 also yielded only 3; neither was fit. First eligible locus in fixed order was **n506**, sources **422/463**, so the remaining cases were not screened or fit. Its old scalar comparator is 22.94193629 (0.00623545 below S13); no external poses were accessed.
- A symbolic role describes owner bearing class, neighboring bearing relationship, and center direction *modulo square symmetry* in the owner’s local frame. Both coordinates are reflected for a left-handed grain, then the center direction is reduced modulo a quarter turn. Positions, lengths, continuous angles, relative offsets, and target-layout features are not exported. The center direction has 32 compass bins; the bearing has 24 bins per quarter turn. Exhaustively test all 24×24×32 label tuples under all eight D4 transforms (147,456 identical-label checks). Labels exclude axial and exactly diagonal owners from the oblique prior.
- Learn a smoothed contact fraction from lower-size directed neighbors within 1.70 widths; training “contact” here is physical SAT gap below 0.012, not mathematically exact touching. Require ≥8 observations and ≥77% smoothed fraction in **both** sizes for a retained bin; at least 4 retained oblique bins, ≥200 predicted neighbors tested in each leave-one-size-out direction, and ≥4 percentage points enrichment over that test group’s background. Four oblique roles pass at n506. Training n422 then testing n463 gives **231/233** (99.1%, background 68.8%); training n463 then testing n422 gives **281/299** (94.0%, background 68.6%). The four final shared bins describe three same-bearing patterns and one shallow-oblique/axial interface pattern. Both hands contribute: in n422 the shared bins have 90/90 left and 159/162 right labels hit; in n463, 99/101 left and 132/132 right. These latter figures describe the selected bins, not another holdout.
- Exact source sides: n422 **20.98189217965836**; n463 **21.96798246645415**. A conventional frame around that n463 geometry gives an upper of **22.96798246645415** for n506; the best coordinate-free reconstruction remains +0.00109360 above even that benchmark. Do not treat either a source-group metric or frame extrapolation as an actual strict target win.

## Paired fit

Both arms use *exactly the same newly embedded full n506 positions per seed*. Embed the n463 symbolic contact graph by sparse least squares using physical support at quantized directions, not original center distances. Generate a bottom and right frame independently. Use both cross-size axial contacts in both arms. Only the treatment adds the four learned oblique classes during the first two optimization stages. Release **all attraction** in the third stage; infer physical SAT separators for hard fitting, then run the same 22 unconstrained-in-role angular/center trust steps with full unit squares. No n506 positions were used to initialize or fit either arm. A successful one-sided frame lift can be used as a comparator, never as coordinates in this experiment.

The strict fitting box was 22.947970. On the clean start just before hard fitting, max inter-square penetration was 0.00282704 axial-only and 0.00290705 with oblique; max centered wall overrun 0.00103333 and 0.00110981. These soft states were not legal. Hard fitting and unrestricted polish produced the table above: **no inter-square overlaps** at the fitted larger widths, but in the strict box even the best global translation leaves the clean pair outside by **0.01057852 / 0.01103078 per limiting wall**. For the best perturbed treatment, excess is **0.01055303**. The all-angle fit was run in a separate process to avoid mixing SciPy/HiGHS thread configurations; all trust proposals returned. No additional target, perturbation sweep, or higher prior weight was tried.

All four intermediate hardened and four final layout CSVs pass all three pinned v20 routes. Raw original n506 passes direct decimal and pandas round-trip identically at **22.94817174055336598563682786924614648348337507893233**; pandas default rejects it for certified overlap. The original accepted width is the benchmark, **not** the fallback.

## Reproduce

From the G9 scratch/export checkout:

```sh
d=research_astra_solver
sh "$d/chiral/run.sh" s13.csv "$d/chiral/replay" local_replay
```

No external input besides own S13 and local dependencies. `capture.py` freezes preflight and symbolic input; `work.py` reads that payload and generated candidates, not S13. `screen.json` retains passed and failed selection evidence; `preflight.json` freezes the chosen four bins. `arm_*.json` include shared start hashes, cross-hand edge counts, soft violations, physical contacts, trust steps and endpoint receipts. `check.py` independently tests the D4 schema, recounts the hard geometries, checks all transports, and then compares against raw S13. To replay only saved evidence:

```sh
d=research_astra_solver
PYTHONPATH="local_replay:seam:$d:$d/compact:$d/orbits:$d/prior530" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$d/chiral/check.py" s13.csv "$d/chiral"
```

Dependencies include existing `prior530/fit.py` (shared loss/metric helpers), `corner456/bevel.cpp` (true untrimmed-square SAT here), and `orbits/slp.py`. Do not distribute temporary `kernel.so` or the duplicate replay folder. Stop this lane: additional learned contacts that are already satisfied deep inside the core have no demonstrated score leverage.
