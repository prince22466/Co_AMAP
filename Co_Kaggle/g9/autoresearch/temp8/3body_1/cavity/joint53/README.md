# Can replacing nine squares jointly add the 53rd?

**No scored improvement.** The clearance-guided patch returned a legal 53-square side of **7.9457657999619203**, better than the random-patch result **8.0320712903709030**, but S13 already packs 53 in **7.8228756555323020**. The guided/control difference **0.0863054904090** survives every pinned v20 transport. That is one paired comparison on one donor, not statistical evidence that this selector generalizes.

| Real n52 donor → n53 | Clearance-guided | Seeded random |
|---|---:|---:|
| Nine removed / stationary remainder | 9 / 43 | 9 / 43 |
| Connected relaxed center cells, pitch 0.1 | 748 | 314 |
| Best unseeded replacement across 32 finite two-bearing graphs | 8 | 9 |
| Zero-overlap merged pool, including original nine | 9 / 206 sites | 9 / 151 sites |
| Rigorous arbitrary-bearing upper, same fixed exterior and box | 13 | 11 |
| Largest inter-square penetration with **10** selected, before → after one joint repair | 0.15224 → 0.05027 | 0.27258 → 0.10916 |
| Largest wall penetration after that repair | 0.02351 | 0.02291 |
| Legal 53, all-center fixed-bearing final fit, minus exact S13 | +0.1228901444 | +0.2091956348 |

## Setup and controls

- S13 has a **0.11576887435** side gap between 52 (7.7071067811865532) and 53. It is the fourth largest adjacent gap in the 26–350 inventory with two explicit S13 groups. Select once; strict experimental box **7.822675**, about 0.000201 under the 53 incumbent. Register n52 with a numerical clearance guard at the lower-left: registered actual side 7.70710711654. Neither the finite search nor joint repair uses any n53 reference coordinates. The inventory reads scalar widths; this is not a blind performance claim.
- **Functional gate:** synthetic 5.13-wide room with 16 fixed guards; 8 distributed tiles occupy an irregular 9-site pocket. The displaced row includes three slightly rotated tiles. With the original 24 poses fixed, an independently replayed rational center/angle cover (0.015 cells × 24 bearing intervals per quarter turn) leaves zero possible unit-square poses anywhere in that room. The search sees only the 16 guards, not the hidden nine or the eight former positions, and reconstructs nine, making a true 25-square side 5.11000001233. This is a coordinated replant, not restoration of one deleted stored site. The same cover confirms the intact real donor cannot accept one additional unit at its fixed registration.
- **Choose the real patch first:** grow size-nine connected sets on the donor center graph (neighbors within 1.53), using axis, diagonal and elongated growth costs. Deduplicate to 353 sets. Cover the whole trial box with 0.1 cells. A square contains a disk of radius 0.5; for a stationary obstacle, exclude a cell if even the disk at its center lies closer than that radius minus the cell's circumradius to the obstacle. Rank by the resulting *relaxed* surviving area. The guided irregular patch is at the top-right end of the oblique seam, donor IDs **4,5,10,21,41,42,44,45,46**. The seeded disjoint control is **1,7,12,16,18,19,27,50,51**. Both relaxed covers are connected; the coarse cells are a selector, not evidence that the hole can be packed. No patch reranking after seeing trial results.
- **Search/repair:** eight bearings; generate centers from obstacle/wall contact vertices and their local lattice translations. Solve 16 bearing pairs × two phase banks per arm by maximum compatible clique. Geometry is checked at full unit size. Then merge up to 16 contact vertices and two independent largest lattice-phase sets per bearing, plus the old nine as an explicit matched lower bound. Certificate on serialized merged sites: use rational trig intervals to admit a conflict only when actual interior overlap is proved, leaving uncertain pairs compatible. The maximal clique upper bound is nine in both; 7,066 / 5,458 actual pair-conflict edges suffice. None of the recorded clique searches timed out. The stronger finite result **does not exclude 10 continuous squares**. The independent all-angle footprint covers contain up to 13.0887/11.51055 square units, including all nine original placements.
- Select a 10-clique after relaxing its maximum pair overlap (10 bisections). One L-BFGS repair per arm moves/rotates all ten incoming squares against all 43 fixed obstacles in the strict box. In the guided pose, nine of nine donor centers moved >0.1 by minimum-distance assignment (RMS 0.409), so this is not a disappearing vacancy or identity replant. Worst SAT overlaps are incoming/incoming in guided and exterior/incoming in control (ids 48/50 and 36/44, with IDs 0–42 fixed in each relabeled array). One final LP releases all 53 centers, keeps angles and selected physical separating faces, and calculates a legal larger size. Only this last full geometry counts. The soft states are diagnostics.
- The legal changed 52-square witnesses did not beat their own source either: best random **7.707207161663513**, +0.00010038; guided **7.822574995467726**, +0.11546821. Guided's best unseeded count was 51, also worse than its own S13. No outcome is a submission offer. Arithmetic jitter from the final clearance dilation is not a packing result; the exposed 'pool' files contain overlapping *alternative poses* rather than submissions.

## Reproduce

From the G9 scratch checkout:

```sh
d=research_astra_solver
sh "$d/joint53/run.sh" s13.csv "$d/joint53/replay" local_replay
```

This invokes only two single-thread workers (one arm each), no network, no paid resources, no upload. Code uses existing helpers under `seam/`, `compact/`, `refill/`, `capacity/`, `three/`, and `corner456/bevel.cpp`. To replay the archived metric and finite certificates without refitting:

```sh
d=research_astra_solver
PYTHONPATH="local_replay:seam:$d:$d/compact:$d/refill:$d/capacity:$d/three" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$d/joint53/check.py" s13.csv "$d/joint53"
```

`selection.json` records removed source indices and source hash. `fixture.json`, `{guided,random}.json` record finite banks and bounds. `{guided,random}_repair.json` contain matched pre/post penetrations and hard fit. `*_states.npz` preserve the mixed finite sites, ten starting poses and final soft full layout; `*_hard53.csv` are the two real legal 53-square witnesses. `checks.json` replays each saved legal endpoint on three v20 routes, compares own counts, and rechecks finite upper bounds. The synthetic and real design is fixed, not a crop or a borrowed motif. No further search on these patches.
