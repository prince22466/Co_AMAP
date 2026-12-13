# Does a learned full-layout prior transfer to square packing?

**Two distinct questions:** restoring a noisy version of an already good layout, and constructing one from independent cold poses. The restoration test passed on n50 and n53. This is not a packing record: the restored states still overlapped. See the separate cold comparison below.

## What was actually trained?

A permutation-equivariant tile-set denoiser predicts a correction to every center and bearing, simultaneously. Each per-tile input has 72 features: its own center, fourth-angle sine/cosine (square symmetry), bounding-wall distances, nearest-neighbor offsets/bearings, and symmetric radial/angular sums over the entire remaining set. A one-step geometry-only projection feature is supplied to both learned arms. A shared, 32-hidden-unit tanh network has **2,435 trainable real parameters**. It sees no tile ID, target contact labels or reference coordinates at inference. The training task is self-supervised denoising with σ=0.085 for each center coordinate and σ=0.10 radians for bearing. Noise, permutations and D4 augmentations do not create new independent layouts.

* **102** owned lower-count archive instances (n<48, true nonflat sub-grid layouts) → **49** distinct same-count geometries under D4/tolerance → **18** operational families after grouping nested translated/D4 motifs.
* A stricter arbitrary-rotation/reflection/translation screen compared **every** lower geometry with both larger holdouts. It embargoes a whole lower family if one member transfers ≥68% of its centers with ≥3 tilted holdout members (and ≥4 centers); or ≥9 centers including ≥4 tilted; or ≥5 tilted centers even without matched axial tiles. Distances ≤0.07, bearing errors <0.030 rad. The stricter last clause caught actual repeats with up to six identical oblique placements when the initial whole-template test found no duplicates. It was added **before fitting** and thresholds were not relaxed afterward. A transformed/translated known embedded positive is detected. This is a conservative operational screen, not proof of unrelated historical authorship or an exhaustive scan of deformed fragments.
* **24 unique templates / 13 surviving families.** One verified representative per family; three held aside for model sanity, **only ten used to fit weights**, 80 augmentations per representative and 24 tile-label draws per augmented layout. All 13 source representations pass pinned v20 normal/round-trip/default. The two higher counts are two independently evaluated *layouts*, not 48 independent geometries. No external coordinates or paid compute. n48/n60 were first proposed but are omitted integer-grid fallbacks; they were not used.
* **Paired control:** the same models, sample counts, observed corruption draws and optimization; in the control the clean bearings are permuted among tile centers **before** adding noise. This intentionally erases center/bearing dependence and may make a synthetic clean control layout geometrically invalid; it is not marketed as alternative legal data. Additional controls are identity and three steps of untrained Jacobi wall/true-SAT center projection.

## Restoration test, not a cold solution

Each of 24 fixed paired corruptions gets the true bounding width and strongly informative approximate pose set. True physical violation is the sum of squared SAT penetration depths plus squared wall exceedances, divided by n. It is not Kaggle score.

| Mean violation | Identity | Three-step geometry projection | Shuffled bearings network | Coupled network | Coupled + projection |
|---|---:|---:|---:|---:|---:|
| n50 | .024722 | .005345 | .006161 | **.003962** | .001168 |
| n53 | .025488 | .005785 | .005915 | **.003901** | .001173 |

The coupled model reduced physical loss versus the shuffled model on 24/24 noises at each count, and versus nonlearning projection on 22/24 and 24/24. It **did not** uniformly dominate: projection alone recovered centers more accurately on all 48 noises (RMSE .0716 vs .0795/.0799), and on one of three smaller held-out families the model made angles worse than leaving them at their noisy values. None of the 288 diagnostic arm/seed endpoints at the larger counts was physically legal under the tight reference box. The two larger shapes do not mutually pass the predeclared leakage-match test. The model was never trained on their poses; those poses were used to embargo similar lower families and for the explicitly nonblind restoration measurement.

## Cold diagnostic

Frozen weights compete against both shuffled-weight and no-network arms. **No target/donor coordinates are supplied to this stage.** For each arm and count use the same 24 independent starts: 12 thinned jittered grids and 12 uniform clouds with random bearings, k=400…423; target 7.92. A single optional network correction precedes the same three untrained geometry sweeps, 5,600 complete four-corner reflected divide/concur steps, and one fixed-bearing center LP. A widened legal refit does not pass 7.92 automatically. This tests each trained prior as a genuine independent initializer, not another repeatedly noised target.

| Recovered side ≤7.92; best exact width | Coupled | Shuffled bearings | Geometry only | S13 |
|---|---:|---:|---:|---:|
| n50 | 3/24; 7.890793 | 3/24; 7.907144 | 3/24; 7.894372 | **7.571429** |
| n53 | 0/24; 8.000202 | 0/24; 8.000115 | 0/24; 8.000252 | **7.822876** |

**Cold gate failed: 3/3/3 pooled successes, no S13 win.** All 144 refits were legal on all three routes; only nine passed the easier diagnostic width. The learned arm had narrower results than each control on 13/24 n50 and 15/24 n53 matched seeds, not enough to establish a useful cold advantage. No new target was authorized on these results.

Results and exact sides are in `cold_receipt.json`; `cold-freeze.json` fixes the rule before the run. Only a strictly better three-route score than S13 counts as a competition gain. The second stage is an out-of-initialization-distribution test on the **same two** already examined counts, not a new held-out family.

## Replay

From the G9 scratch/export checkout (`.` contains the source CSVs):

```sh
d=research_astra_solver/setdenoise
sh "$d/run.sh" . "$d/replay" local_replay
sh "$d/coldrun.sh" . "$d/replay" local_replay
```

Files: `freeze.json`, `data.py`, `embargo.py`, `model.py`, `eval.py`, `check.py`, `run.sh`, `cold-freeze.json`, `coldcheck.py`, `final.py`, `coldrun.sh`; `audit.json`, `embargo.json`, `training_only.npz`, `model_{0,1}.json`, `weights_{0,1}.npz`, `eval.json`, `checks.json`, `cold_{0,1,2}.json`, `coldbest_{0,1,2}_{50,53}.csv`, `cold_receipt.json`. The two independent compiler/CPU workers never exceed two cores; cold elapsed seconds need not replay byte-for-byte. The frozen CSV evidence is checked on three pinned v20 transports.
