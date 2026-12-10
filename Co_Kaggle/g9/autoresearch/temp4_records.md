# Temp 4 vector balancing at n = 367

The target was a 367-square packing inside the reported box of side **19.6675474206652**. The common starting point was Temp 3's 366-square donor, which v20 verified at side **19.645802047012452**. It contains a connected strip of 76 tilted squares. [Temp 3 results](temp3/bottleneck_sweep/results.csv) · [Reported frontier](common/records/2026-12-09/submission_9_frontier_gaps.csv)

## Experiment

Order eight displacement increments along the strip's long axis. For each sign pattern, turn the running sum into a displacement field and subtract the linear interpolation of its final sum. This pins both endpoints. The balanced arm enumerates all 256 sign patterns and selects one with the smallest peak displacement after pinning. The random arm uses the same eight vectors with independently sampled signs. Each arm has four vector sets at step length 0.045 and four at 0.125. The paper motivates controlling drift along a fixed order. The experiment optimizes the endpoint-pinned displacements for this geometry. [OpenAI preprint](https://github.com/openai/math/tree/main/preprints/The-Euclidean-Steinitz-Bergstrom-theorem-September-24-2026) · [Experiment runner](temp4/balance_bands.py)

A fixed-angle LP projects the desired translations onto separating-axis and wall constraints. The first run projects the tilted strip alone and lets row exchange rebuild the interface. The second keeps the mixed contacts with the upright squares feasible as well. It adds a small clearance to the donor before solving. Both runs use the same vector sets and sign choices and include an unperturbed control. Every seed receives the same quick row sweep, starting at the reported side, and four attempts to insert the final square with angles free during pressure repair. The runner passes any saved full-count layout to v20. [Donor and sign data for the first run](temp4/n367/seeds.csv) · [Donor and sign data for the second run](temp4/n367_preserve_rows/seeds.csv)

## Results on 2026-12-09

The two CPU runs evaluated **5,555,736 row plans and 136 insertion attempts**. The unchanged donor provided the best count of 366 in the first run. Preserving mixed contacts recovered that count for every tested signing in the second. Both runs ended without a new full-count layout, and **Submission 9 still leads at 22.078702196586846**. The v20 metric certified three sampled one-short layouts from the second run at side **19.645802513157470**. [First run results](temp4/n367/results.csv) · [Second run results](temp4/n367_preserve_rows/results.csv) · [Sample v20 checks](temp4/n367_preserve_rows/guarded_donors_v20.csv)

| Contacts enforced by the LP | Arm | Seeds | Best count at 19.667547 | Median peak shift after LP | Smallest maximum insertion violation |
|---|---|---:|---:|---:|---:|
| Within tilted strip | Control | 1 | 366 | 0 | 0.016707 |
| Within tilted strip | Balanced | 8 | 355 | 0.047949 | 0.016068 |
| Within tilted strip | Random | 8 | 351 | 0.148434 | 0.007248 |
| Within strip and at upright rows | Control | 1 | 366 | 0 | 0.016841 |
| Within strip and at upright rows | Balanced | 8 | 366 | 0.008063 | 0.016139 |
| Within strip and at upright rows | Random | 8 | 366 | 0.011980 | 0.016220 |

In the first run, balancing kept more squares in six of eight paired row sweeps. The random arm produced the smallest remaining wall or overlap violation in insertion. With mixed contacts preserved, the LP reduced the median peak shift from **0.047949 to 0.008063** for balanced starts and from **0.148434 to 0.011980** for random starts. These comparisons match the displacement vectors and search budget within each pair. The applied shifts can differ in size after sign selection and projection. A targeted follow-up would release contacts in one small region at the interface so a few adjacent squares can change neighbors while preserving the surrounding rows. [First run totals](temp4/n367/result.json) · [Second run totals](temp4/n367_preserve_rows/result.json) · [Best insertion residual](temp4/n367/random_05/insertion_trials.csv)

## Reproduce

From the repository root, use the same shared dependencies, row-exchange executable, and pressure library as Temp 3. Use fresh output directories for each replay. [Tool setup](temp3/README.md#reproduce-from-the-repository-root) · [Pressure library](common/README.txt)

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = (Resolve-Path 'autoresearch/temp1/packages').Path
python -B -m autoresearch.temp4.balance_bands autoresearch/temp4/replay_n367
python -B -m autoresearch.temp4.balance_bands autoresearch/temp4/replay_n367_preserve_rows --preserve-rows
```

## Expanded n = 367 sweep

The expanded signing sweep uses 96 pairs plus the original donor. Each pair releases upright contacts in a square patch around one tilted-to-upright contact. Only tilted squares inside that patch can move in the first LP. The LP preserves all other contacts and retains the placement of the unaffected squares. Row exchange then tries to fill the changed interface. The insertion search looks for new centers inside the selected patch before whole-layout pressure repair. An insertion site has to be at least 0.43 from the other sites chosen for that seed, so the recorded attempt count can be below the requested six per seed. [Patch selections](temp4/n367_expanded/paired_patches/seeds.csv) · [Running counts](temp4/n367_expanded/paired_patches/progress.csv)

The finite-patch searches build placements against a fixed exterior at the reported side and at **19.681410828511396**, just below Submission 9. The first pass uses up to 600 placements per local solve. The second uses a three-second cap, up to 1,000 placements, and includes tangency intersections. Separately, the rigid-turn experiment rotates the centers and angles of one contacting tilted group as a unit. It starts from the incumbent and two archived full-count layouts. The insertion retry experiments take the lowest reported-box violations across distinct paired patches and try three longer repair schedules. [Reported-box placements](temp4/n367_expanded/reported_placements.csv) · [Near-incumbent placements](temp4/n367_expanded/near_incumbent_placements.csv) · [Rigid-turn runner](temp4/turn_band.py) · [Retry runner](temp4/retry_insertion.py)

```powershell
python -B -m autoresearch.temp4.balance_bands autoresearch/temp4/replay_expanded --patch-radii 2.45 3.25 4.1 --pairs-per-step 48 --starts 6 --workers 3 --seed 41936724
python -B -m autoresearch.temp4.turn_band autoresearch/temp4/replay_turns --workers 1
python -B -m autoresearch.temp4.retry_insertion autoresearch/temp4/replay_expanded autoresearch/temp4/replay_retries --selection autoresearch/temp4/n367_expanded/retries_early/selected.csv
python -B -m autoresearch.temp4.retry_insertion autoresearch/temp4/replay_expanded autoresearch/temp4/replay_final_retries --selection autoresearch/temp4/n367_expanded/retries_final/selected.csv
```

### Expanded sweep results on 2026-12-09

The expanded CPU sweep completed all 193 starts. It evaluated **31,536,972 row plans** and ran **907 insertion attempts**, followed by **60 deeper repair schedules**. The row-plan count includes two upright-angle cutoffs that give the same classification for these fixed-angle seeds. Counting just one cutoff gives 15,768,486 evaluations. Both the balanced and random arms reached 366 squares at the reported side. Across the 96 pairs, balanced shifts gave a higher count in 32 pairs, random shifts in 40, and 24 tied. [Run totals](temp4/n367_expanded/result.json) · [Per-start results](temp4/n367_expanded/paired_patches/results.csv)

The fixed-boundary runs tested **165 local repackings** across the two box sizes. The solver ruled out a full patch packing in 15 of the finite placement sets, and the remaining 150 trials reached the solve limit. The **75 rigid-turn starts** came closest to the incumbent at a floating-point side of **19.681512648688**, about 0.00000182 wider than Submission 9. Longer insertion retries reduced the smallest maximum overlap or wall violation to **0.006945** at the reported side. The run produced no full-count improvement, so **Submission 9 still leads at 22.078702196586846**. [Fixed-boundary trials at the reported box](temp4/n367_expanded/patch_reported/trials.csv) · [Fixed-boundary trials near the incumbent](temp4/n367_expanded/patch_near_incumbent/trials.csv) · [Rigid-turn trials](temp4/n367_expanded/rigid_turns/trials.csv) · [Early retries](temp4/n367_expanded/retries_early/trials.csv) · [Final retries](temp4/n367_expanded/retries_final/trials.csv)

## 100 million row evaluations and 9,000 insertions

The larger CPU run starts from the verified 366-square predecessor and two 366-square donors made by removing a square near opposite ends of the incumbent's tilted-to-upright interface. Local LPs generate paired balanced and random shifts. The row runner reuses conflicts for recurring placements and skips the second angle cutoff when it classifies every square the same way as the first. The replay check preserved box counts and full-count coordinates. A separate control with an intermediate angle still used both cutoffs. The counted evaluations include the three box anchors and can revisit equivalent placements through different row patterns. [Runner source](common/cpp/row_exchange.cpp) · [Replay checks](temp4/n367_100m/runner_check) · [Seed bank](temp4/n367_100m/run/bank.csv)

The insertion counter counts one proposed placement after both short pressure repairs. Every attempted placement and its final residual are logged. The screen uses 75 iterations in an expanded box and 135 at the chosen target. It keeps one finalist per batch, ranks the reported-box and near-incumbent batches separately, and runs two deeper schedules on the 40 selected starts. The reported side is **19.6675474206652**, and the second screen box is **19.681390828511397**. The small validation run is separate from the requested totals. It found a v20-valid full-count layout at side **19.68160202437984**. [Budget runner](temp4/budget_sweep.py) · [Live budget](temp4/n367_100m/run/progress.json) · [Validation result](temp4/n367_100m/smoke/result.json)

```powershell
python -B -m autoresearch.temp4.budget_sweep autoresearch/temp4/replay_100m --binary autoresearch/temp4/n367_100m/row_exchange.exe --row-budget 100000000 --attempts 9000 --finalists 40 --pairs-per-step 44 --workers 4
```

### Results on 2026-12-09

The main CPU sweep finished **100,151,028 row evaluations across 241 starts** and **exactly 9,000 insertion attempts**. Of the insertions, 5,983 used the reported box and 3,017 used the box just below the incumbent. The row sweep's best count in the reported box was **366**. [Run receipt](temp4/n367_100m/run/result.json) · [Row trials](temp4/n367_100m/run/row_trials.csv) · [Insertion trials](temp4/n367_100m/run/insertion_trials.csv)

The 40 deeper repairs included 35 starts from the incumbent-derived donors and five from the original predecessor. The smallest remaining overlap or wall violation at the reported side was **0.0011448107**, from the donor that removed square 13 of the incumbent. The main run certified **37 full-count layouts** with v20. Warm LP polishing on the three best row starts independently produced a valid side of **19.681510920249765**, only **0.000000091738369** wider than the incumbent. **Submission 9 still leads at 22.078702196586846.** [Finalist repairs](temp4/n367_100m/run/finalists.csv) · [Main v20 checks](temp4/n367_100m/run/v20_checks.csv) · [Polished v20 check](temp4/n367_100m/run/row_polish/v20_check.csv)

## What the n = 367 results point to

Submission 8 and Submission 9 have the same v20 side for n = 367, **19.681510828511396**. Temp 1 tried GPU screening, contact-guided perturbations, and local refills. Temp 2 tried larger donors, rectangle compositions, and separating-face changes. Its fixed-contact LP already gave a floating-point side of **19.68151092025172**, essentially the same side as the latest polished layout. Temp 3 and Temp 4 each fit 366 squares at the reported side. The larger Temp 4 sweep most clearly improved the quality of the near-feasible insertion starts. [Submission 8 sides](common/records/2026-12-07/submission_8_verified_sides.csv) · [Temp 1 contact release](temp1/contact_release_deep_trials.csv) · [Temp 2 contact changes](temp2/contact_switch/first/trials.csv) · [Temp 3 reported-box trials](temp3/bottleneck_sweep/reported_boxes/367/trials.csv)

The latest gap above the incumbent is sensitive to numerical clearance. Re-solving the fixed-angle contact LP on the polished layout with a pair clearance of `5e-9` gave a v20-valid side of **19.681510920252758**. At a clearance of `5e-10`, v20 accepted **19.681510837685015**, about **0.00000000917** above the incumbent. With zero prescribed clearance, v20 rejected the resulting decimal coordinates for overlap. After aligning the polished layout with the incumbent, their near-contact graphs shared 877 of 1,062 edges at a gap tolerance of 0.002. [Shared contact model](common/contact_lp.py) · [Polished layout](temp4/n367_100m/run/row_polish/shorter_seeds.csv)

At the reported side, **91 of 4,118** short insertion screens from the two incumbent-derived donors ended with maximum violation below 0.003. The original 366-square predecessor had **zero of 1,865** below that threshold at the same side. Replaying the closest finalist from the donor that removed square 13 reproduced the maximum violation of **0.0011448107**. The four largest pair violations clustered near the lower-left interface, including one involving the inserted square. There were also **55 pair violations and nine wall violations above 0.0005**, with those pair contacts spanning about **18.17 by 17.59** in the box. [Screening trials](temp4/n367_100m/run/insertion_trials.csv) · [Closest finalist](temp4/n367_100m/run/finalists.csv) · [Saved finalist starts](temp4/n367_100m/run/finalist_starts.npz)

A fixed-angle, fixed-face LP at the reported side reduced the maximum violation to **0.000714915** under the same native pressure check. The model still required side **19.682098** to satisfy its fixed-angle separation constraints, even with zero prescribed pair clearance and translations of up to 0.12. Its largest contact weights were near the lower-left cluster and also reached the upper part of the left column. The next experiment to prioritize is rebuilding that lower-left junction from the square-13 donor, with a coupled refit of the left column and bottom edge. Use the fixed-side LP to rank the remaining violations and v20 to check every shorter full packing. The earlier finite-window searches had 150 solver-limit outcomes, so a focused search with a stronger solver or a longer per-window budget still has room to test different arrangements. [Fixed-boundary results](temp4/n367_expanded/result.json) · [SAT selection tool](temp2/packing_sat.py)

## Follow-up at side 19.680000

The target for this CPU run was a v20-certified packing of **367** squares at side **19.680000** or below. Submission 9's certified side is **19.681510828511396**. Replacing only this group at the target side would lower the overall score by **0.00007886460634**, to approximately **22.078623331981**. The box of side 19.6675474206652 from the reported frontier was a separate, more aggressive target. [Verified incumbent sides](common/records/2026-12-09/submission_9_verified_sides.csv)

- Eject one of seven incumbent squares and pressure-refit the remaining 366 into a box of side 19.679500. Try the same compression on the previous square-13 finalist with its inserted square removed. Check the donors with v20 at count 366. [Donor measurements](temp4/n367_target/donors.csv)
- Rebuild the lower-left junction in six overlapping windows with the other squares fixed. Generate candidates from wall positions and intersections of contact lines, then use SAT to select nonoverlapping positions. The relaxed run gives the fixed exterior extra space. The diversity run also requires three selected positions more than 0.095 units or 0.07 radians from their closest incumbent sites after the same spacing adjustment. Certifying the SAT answer applies to the enumerated positions. [Repack runner](temp4/repack_junction.py) · [SAT solver](temp2/packing_sat.py)
- Fit full-count starts with native pressure repair followed by an elastic LP. The LP minimizes a shared wall and separation slack at the fixed target side, using progressively smaller translation and angle bounds. Use the original nonlinear pressure check to accept the LP proposals. Retest eight geometrically changed SAT seeds with gradual box shrinkage before the fixed-box fit. [Refit runner](temp4/fit_junction.py) · [Shared LP](common/polish.py)
- Pin one group of tilted junction squares to shifted angles in each trial, refit their centers and free squares, then release the angles of the most promising starts for a deeper refit. Separately try each deletion from the verified 368-square layout, solve selected separating-face disjunctions at fixed angles, and search rectangular compositions at resolution 50. [Angle runner](temp4/pin_junction_angle.py) · [Deletion runner](temp4/drop_neighbor.py) · [Face switch runner](temp2/contact_switch.py) · [Composition runner](temp2/rectangle_composition.cpp)
- In a final variant, allow overlaps of up to 0.03 or 0.065 along a patch's interface with the fixed exterior. Continue enforcing separation between the selected sites inside the patch. Send these full-count starts to pressure repair, with the surrounding rows free to move. The starts are saved in `repair_seeds`. [Interface-slack runner](temp4/repack_junction.py)

| Search | Budget | Best result |
|---|---:|---|
| Donor compression | 8 donors | Seven v20-valid 366-square layouts at about 19.679500. [Donors](temp4/n367_target/donors.csv) |
| Fixed-exterior SAT | 72 windows at 19.680000 and 19.684000 | 58 unsatisfiable and 14 ruled out by the clique bound, for the enumerated placements. [Trials](temp4/n367_target/junction_sat/trials.csv) |
| Relaxed fixed-exterior SAT | 72 windows | 25 full-count starts. v20 accepted the closest checked start at side 19.740269211953. [Trials](temp4/n367_target/junction_soft/trials.csv) |
| SAT with at least three substantially moved squares | 48 windows | 30 full-count starts. The best starting side was 19.807108767724. Two windows reached the solver limit. [Trials](temp4/n367_target/junction_novel/trials.csv) |
| Fixed-side refits | 102 starts from the incumbent and earlier finalists | Smallest maximum violation at 19.680000 was **0.000075764839**. After adding pair clearance, v20 measured this layout at side **19.681562721615**. [Refits](temp4/n367_target/elastic/trials.csv) · [v20 readings](temp4/n367_target/contact_diagnostics.csv) |
| Gradual compression of changed junctions | 27 starts, including three incumbent controls | Best maximum violation was **0.000076406098**. v20 measured that layout at **19.681576694425** after adding clearance. [Compression trials](temp4/n367_target/novel_compression/trials.csv) · [v20 readings](temp4/n367_target/contact_diagnostics.csv) |
| SAT with interface slack and subsequent refits | 36 windows, 5 full-count seeds and 18 refits including three incumbent controls | Best maximum violation was **0.000076385696**. v20 measured that layout at **19.681575482862** after adding clearance. [Slack trials](temp4/n367_target/junction_slack/trials.csv) · [Diverse slack trials](temp4/n367_target/junction_slack_novel/trials.csv) · [Refits](temp4/n367_target/slack_refits/trials.csv) |
| Pinned angles followed by release | 72 pinned tests and 8 deeper refits | The best result came after releasing a seven-square group rotated by 0.004 radians. The maximum remaining violation was **0.000075724673**, the smallest in this run. [Pinned trials](temp4/n367_target/pinned/pinned_trials.csv) · [Released angles](temp4/n367_target/pinned/released_trials.csv) |
| Delete one square from the 368-square packing | 368 deletion screens, 12 deeper refits | Best maximum violation was **0.0006073001**. [Screens](temp4/n367_target/drop368/screen.csv) · [Refits](temp4/n367_target/drop368/refits.csv) |
| Fixed-angle face switches | 6 starts, up to 48 disjunctions each | Best floating-point side was **19.681510920223**. All six mixed-integer runs reached their time limit. [Face trials](temp4/n367_target/face_switches/trials.csv) |
| Rectangle composition | One grid at resolution 50 | 366 squares fit in the target box by straight cuts. Testing phased cuts kept that count. [Composition trial](temp4/n367_target/composition50/trials.csv) |

For the best changed-junction compression, matching squares by minimum total squared center displacement recovered **821 of the incumbent's 915 near-contact pairs**. A pair counts as near contact at a separating gap of 0.002 or less. The compressed layout had one substantially moved square under the center and angle thresholds in the SAT search. The other changes reduced as the surrounding rows tightened. [Contact diagnostics](temp4/n367_target/contact_diagnostics.csv)

The run ended with Submission 9's **19.681510828511396** still the best verified side for 367 squares, **0.001510828511396** above the target. Submission 9's verified overall score is **22.078702196586846**. [Run receipt](temp4/n367_target/result.json)

Run the fixed-side refit and interface-slack searches from the repository root. The saved donors are the inputs for the SAT runs. Use fresh output directories for each replay.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = ((Resolve-Path 'autoresearch/temp1').Path,
                   (Resolve-Path 'autoresearch/temp1/packages').Path,
                   (Resolve-Path 'autoresearch/temp2/regions/.sat').Path) -join ';'
$base = 'autoresearch/temp4/n367_target'
python -B -m autoresearch.temp4.fit_junction autoresearch/temp4/replay_target --from-screen 8 --from-certified 8 --variants 6 --rounds 7 --workers 3
python -B -m autoresearch.temp4.repack_junction autoresearch/temp4/replay_slack "$base/incumbent_13.csv" "$base/near_finalist_366.csv" --boxes 19.68 19.700 --interface-slack .03 --sites 2600 --seconds 6 --workers 2
python -B -m autoresearch.temp4.repack_junction autoresearch/temp4/replay_slack_novel "$base/incumbent_13.csv" "$base/near_finalist_366.csv" --boxes 19.68 --interface-slack .065 --min-changed 3 --sites 2900 --seconds 6 --workers 1
```

## Large restart sweep at n = 367

This run sets a budget of **81,920 new full-layout starts** for the same **19.680000** target. The parent bank contains Submission 9, earlier full-count repairs, SAT junction rebuilds, and near-feasible pressure results. The restart generator chooses a tilted-to-upright contact and applies one of six moves. These slide one side, twist both sides, split the tilted strip, move two regions in opposite directions, release two sites, or relocate one square. The same 30 parents and six moves are sampled at all three screen sides. Each start has its own seed and the run checks for duplicate starting coordinates before counting it. [Runner](temp4/restart_sweep.py) · [Run configuration](temp4/n367_80k/main/config.json)

The compiled screen uses up to 16 pressure repair iterations in a looser box, followed by up to 36 at the assigned side. Those sides are 19.680000, 19.681460828511394, and 19.693510828511396. The loose box adds between approximately 0.024 and 0.142, depending on the initial move. The shortlist keeps low-loss starts across box sizes, move types, displacement amplitudes, and the number of centers still moved after screening. The first 144 shortlisted layouts get longer L-BFGS refits. The final 36 also get an elastic separating-axis LP at the fixed 19.680000 target. Gradient evaluations and follow-up refits have separate counters. [Compiled screen](common/cpp/screen_pressure.cpp) · [Screen log](temp4/n367_80k/main/screen_trials.csv)

```powershell
$base = 'autoresearch/temp4/n367_80k'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = (Resolve-Path 'autoresearch/temp1/packages').Path
g++ -std=c++20 -O3 -DNDEBUG -shared -static -static-libgcc -static-libstdc++ autoresearch/common/cpp/pressure.cpp autoresearch/common/cpp/screen_pressure.cpp -o "$base/screen_pressure.dll"
python -B -m autoresearch.temp4.restart_sweep "$base/replay" --library "$base/screen_pressure.dll" --starts 81920 --refits 144 --deep 36 --workers 4 --seed 36782027
```

A separate refit varies the side alongside the centers and angles. It minimizes overlap and wall penalty plus a term proportional to side length. Two schedules start with different pressure to shrink the box and gradually reduce that pressure. The runner picks 24 seeds across move types and box sizes, and runs both schedules per seed. The box-side derivative matched a finite-difference calculation on a saved finalist. [Side optimization runner](temp4/free_side_refit.py) · [Trial log](temp4/n367_80k/free_side/trials.csv)

### Large sweep results

The main run completed **81,920 distinct starts** and **4,588,837 pressure gradient evaluations** on four CPU workers. In **42,574** starts, at least seven centers remained more than 0.09 away from their positions in the corresponding parent after screening. The main run took about **8 minutes 27 seconds**, including the longer refits. Its 144 longer refits, 36 deeper fixed-side refits, and the separate 48 free-side refits were follow-ups to the initial starts. [Main receipt](temp4/n367_80k/main/result.json) · [Free-side receipt](temp4/n367_80k/free_side/result.json)

| Refit stage | Trials | Shortest side confirmed by v20 | Smallest maximum violation at 19.680000 |
|---|---:|---:|---:|
| L-BFGS and initial LP polish | 144 | 19.682205749170 | 0.000136588838 |
| Deeper fixed-side refit | 36 | **19.681565186473** | **0.000076341161** |
| Free-side optimization | 48 | 19.682406619786 | 0.000299941481 |

The shortest new packing is from start **54788**, a split of the tilted strip screened at **19.681460828511394**. On matching centers to Submission 9, it retained **818 of 915** near-contact pairs within gap 0.002, and one center moved more than 0.09. Submission 9 remains the best verified packing at **19.681510828511396**. The shortest new packing is **0.000054357962** wider. [Shortest new layout](temp4/n367_80k/main/deep_closest.csv) · [Deeper refit log](temp4/n367_80k/main/deep_trials.csv)

## Eight million local starts at n = 367

The published comparison side supplied for this run is **19.667547420661**. Side **19.680000** remains the intermediate milestone. The four screen sides are 19.667547420661, 19.680000, 19.691, and 19.714. The bank contains 32 full-count parents, including the two best documented layouts from the previous sweep's separate refit methods. [Inputs and benchmark](temp4/n367_8m/main/config.json)

Each start changes one to seven sites in a full layout. The six move families reorient a single site, rotate opposite sides of a contact, introduce a kink in a row, release a mixed corner, move two junctions, or reorder a small cavity. The screen evaluates the changed walls and contacts and allows two bounded gradient steps with the outside fixed. The 0.58 center displacement bound determines which fixed neighbors can touch a moving square. Every pair of moving squares is included. Restoring the unchanged part of the parent gives the whole-layout pressure energy, and the runner checks that energy against the full native calculation for each promoted candidate. [C++ screen](temp4/junction_trials.cpp) · [Checkpoint and refinement runner](temp4/junction_sweep.py)

The screen finished **8,000,000 distinct starts** across **80 checkpointed shards**, with **24,000,000 local objective evaluations**. Of these starts, **2,000,064** used the published box. After repair, **5,501,364** starts retained at least two centers displaced over 0.10 or angles changed over 0.095 radians. The scan and fingerprint check took about **26 seconds** on four CPU workers. Each shard keeps its shortlist and 64-bit starting fingerprints. These checkpoints were used to check the complete count and uniqueness. [Screen receipt](temp4/n367_8m/main/screen_result.json)

The shortlist keeps low-loss candidates across move families, box sizes, junction locations, and change sizes. The whole-box refit can move any square and is followed by fixed-side refits on the strongest candidates. A separate anchored run keeps changed sites within a small translation and angle range while the rest of the box relaxes, then releases the anchors and refits at both target sides. [Anchored refit runner](temp4/refit_anchored_junctions.py)

```powershell
$base = 'autoresearch/temp4/n367_8m'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = (Resolve-Path 'autoresearch/temp1/packages').Path
g++ -std=c++20 -O3 -DNDEBUG -march=native -static -Wall -Wextra autoresearch/common/cpp/pressure.cpp autoresearch/temp4/junction_trials.cpp -o "$base/junction_trials.exe"
python -B -m autoresearch.temp4.junction_sweep "$base/replay" --executable "$base/junction_trials.exe" --library autoresearch/temp1/pressure.dll --starts 8000000 --batch 100000 --refits 288 --deep 48 --workers 4
python -B -m autoresearch.temp4.refit_anchored_junctions "$base/replay" "$base/replay_anchored" --library autoresearch/temp1/pressure.dll --count 18 --workers 2
```

### Eight million start results

The run finished **354 follow-up refits**. Of the 288 initial whole-box refits, 90 were promoted from the screen at 19.667547420661. At that side, the anchored run's smallest maximum overlap or wall violation was **0.001168169631**. At the intermediate side, the deeper fixed-side run reduced the smallest maximum violation to **0.000075624708**. [Main receipt](temp4/n367_8m/main/result.json) · [Anchored receipt](temp4/n367_8m/anchored/result.json) · [Anchored trials](temp4/n367_8m/anchored/trials.csv)

| Refit stage | Trials | Shortest side confirmed by v20 |
|---|---:|---:|
| Whole-box refit | 288 | 19.682177492050 |
| Deeper fixed-side refit | 48 | **19.681561280780** |
| Anchored refit at both targets | 18 | 19.681826580097 |

The shortest new packing came from **start 6308900**, a cavity reorder screened at side 19.691. After matching centers to Submission 9, it retained **839 of 915** near-contact pairs within gap 0.002. Every matched center was within 0.09 of its counterpart. Submission 9 still leads at **19.681510828511396**, **0.013963407850396** above the published comparison side. The best new layout is **0.000050452268** wider than Submission 9. [Shortest new layout](temp4/n367_8m/main/refinement/deep_closest.csv) · [Deeper refit log](temp4/n367_8m/main/refinement/deep_trials.csv)

## Decimal center tightening at n = 367

The strict side threshold for this run was **19.681510828511396**. Submission 9's recalculated v20 side was **19.68151082851139604188329039580968145304792678024231**. Its smallest separating-axis margin was about **8.90 × 10⁻¹⁶**. Uniform contraction of the centers preserved positive gaps and gave a verified side of **19.68151082851138034287135781575970744535626360320548**. [Tightening runner](temp4/tighten_decimal.py) · [Verification receipt](temp4/n367_precision/result.json)

The fixed-angle LP distributes the contact slack across the layout. It uses 80-digit contact and wall margins and expresses proposed center shifts in units of `1e-15`. The winning trial allowed each center coordinate to move up to `2e-13`, relative to the translated input, and asked for a positive separation margin of `1e-21`. Its serialized layout passed v20 at **19.68151082851130295180249292084361053665974657593177**, an improvement of about **9.31 × 10⁻¹⁴** over Submission 9. Every angle is unchanged. The two trials with larger shift bounds were rejected by v20 for tiny overlaps. [Verified 367-square layout](temp4/n367_precision/best_367.csv) · [Full trial results](temp4/n367_precision/result.json)

### Submission 10 CSV round-trip sensitivity

Kaggle reported **22.0953271960** for Submission 10. The decimal-file check had predicted **22.078702196586843**. Passing the uploaded layout's coordinates through pandas float64 parsing and CSV serialization makes v20 reject `n=367` for overlap. In the simulated round-trip pipeline, Submission 9's `n=367` passes and replacing it with the grid fallback gives **22.095327196011606**, matching the Kaggle result to the displayed precision. The live evaluator's internal parsing steps were not independently observed. [Kaggle score log](../submissions/submissions.txt) · [Parsing tests](temp4/n367_roundtrip/result.json)

The replacement uses a larger separation margin and centers the coordinates around the enclosure midpoint to reduce rounding error. It passes v20 with decimal strings and with both float64 parser modes tested. The float64 round-trip side is **19.68151082851134889268256823333580546118817342802553**. The full replacement portfolio scores **22.078702196586846** in the local float64 round-trip simulation, the same aggregate score as Submission 9. [Round-trip tightening runner](temp4/tighten_roundtrip.py) · [Full replacement CSV](../submissions/submission_10_roundtrip.csv) · [Portfolio verification](temp4/n367_roundtrip/portfolio.json)
