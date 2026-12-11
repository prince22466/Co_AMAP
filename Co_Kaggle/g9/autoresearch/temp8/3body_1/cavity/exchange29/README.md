# n=29 post-hoc contact exchange: recovery gate passed; no S13 gain

**Best three-route side: 5.9343420396129020.** The previous independently generated 29-square start measured 5.948318737442961. Both exchange arms pass the diagnostic bar of 5.9404501164, but the incumbent S13 is still **better**, at 5.9338334626769332. The remaining gap is 0.000508576935969. This is a post-hoc recovery result, not a held-out result, submission, new best for n=29, or aggregate gain. The n29 lane stopped after the matched follow-up.

| Start and intervention | Best side verified on all three pinned v20 routes |
|---|---:|
| Unchanged start | 5.948318737442961 |
| Same start, direct nonlinear contraction, no exchange | 5.942732191161576 |
| Target-contact exchange then shared contraction | 5.934342513281857 |
| Neighborhood-matched decoy exchange then shared contraction | 5.934343205730145 |
| Additional role/angle contraction, targeted lineage | 5.934342513281857 |
| Additional role/angle contraction, decoy lineage | **5.934342039612902** |
| S13 reference, lower is better | **5.933833462676933** |

## What actually changed?

At signed SAT or wall gap <0.015, the best decoy finalist loses contacts (12,15) and (22,23), and gains (14,15) relative to the starting layout (zero-based square IDs). Tile 23 becomes tilted rather than axial. Both winners now have 15 tilted tiles rather than 14; the reference does not. Thus near-reference side does not mean reference geometry was recovered. Against the 6-by-6 grid reference, the best recovers (6−5.93434204)/(6−5.93383346) = **99.2314%** of the known sub-grid improvement.

Targeted exchanges beat gap/edge-type matched decoys on 100 of 135 paired numerical center LPs (30 worse, 5 ties within 10⁻⁶; median target-minus-decoy −0.02666). However, the decoy produced a better raw finalist, and after the shared nonlinear polish both arms reached almost the same side. The final best came from the decoy lineage. These results favor geometry exchanges plus free-bearing nonlinear contraction over directly contracting this one start; they do **not** show that explicit reference edges are necessary, a generalizable selector, or a passing blind test.

## Data boundary and paired experiment

1. **Start:** `../rowphase29/best_0.csv`, generated previously from n28 inputs; SHA-256 `a4e14dab4e792110f7706d97d095da1f3233f1e063f808c79755b3933da5284f`. After the blind test was closed the n29 reference had already informed structural hypotheses.
2. **Diagnostic only:** `diagnose.py` matches the source to S13 n29 over D4 and center Hungarian assignment (RMS 0.275899). It exports only binary tile–tile and tile–wall edges, not reference center coordinates, distances, angle values, edge lengths or transformations. At tolerance 0.015 there are 7 reference-only edges (6 tile/tile) and 10 source-only edges (8 tile/tile).
3. **Paired seeds:** For each missing contact, choose a narrow incident neighborhood and a broader local neighborhood; additionally test the aggregate mismatch set. Nine deterministic variants per neighborhood give **135 trials per arm**. The targeted arm asks missing edges to close and source-only edges to open. The decoy draws other pairs in random local regions, matching numbers, starting gaps and wall-vs-pair types. It is not a new independent blind control: matching counts and gaps uses the targeted trial schedule; chance target-edge matches are allowed. Both arms use the same source, movement freedoms, angle-perturbation schedule and optimizer caps.
4. **Common fit:** Material is always modeled as full-size squares; intermediate geometries may overlap. At the artificially encouraged exchanges, optimize true intersection area then signed SAT depth; remove all custom edge springs, release all 29 centers/bearings and apply the same hard-face center LP. Rank numerical fits; run constrained SLSQP with current SAT/wall inequalities on at most eight distinct best endpoints per arm. Metric-rejected candidates never count. A plain one-start nonlinear contraction is an ablation, not a substitute for the equal-budget decoy; its unguarded hard LP was rejected, so its reported number uses documented 10⁻⁷ uniform center dilation.
5. **Last bounded contraction:** Under identical schedules on the two verified winners, permit every one of the 15 tilted tiles to reverse bearing, with or without a signed-role exchange. For each of 15 choices test no freed tile and 5 neighbor-distance ranks for allowing another tile to become axial: 90 switched plus 1 unchanged per arm. All centers can move; constrained optimization and hard refinements use no reference adjacency or target poses. None of the 90 forced-positive trials per arm improved its parent (best numerical side was at least 6.00000010 in both). The small decoy final gain comes from the unchanged-role contraction.

## Reproduce

From the G9 scratch/export root containing `local_replay`, `seam` and both source CSVs:

```sh
sh research_astra_solver/exchange29/run.sh s13.csv \
  research_astra_solver/rowphase29/best_0.csv \
  research_astra_solver/exchange29/replay local_replay
```

`edges.cpp` uses analytic derivatives for the winning SAT gap and wall support (seed-independent directional finite differences are checked before running). `fit.py`/ `contract.py` only take the generated start/finalists and the local working directory, not the S13 source. `check.py` independently reads winner bytes, checks all three official parser routes, re-evaluates the source and S13, and records the graph and paired comparisons. `graph.json`, `specs.json`, `rows_{0,1}.json.gz`, `arm_{0,1}.json`, `contract_{0,1}.json`, `direct_start.csv`, `best_{0,1}.csv`, `contract_best_{0,1}.csv`, `checks.json` are the canonical receipts. Final hashes are in `checks.json`; arm 0 = targeted, arm 1 = decoy.

Independent replay reproduced the full checks.json and the best decoy witness bytes exactly.
