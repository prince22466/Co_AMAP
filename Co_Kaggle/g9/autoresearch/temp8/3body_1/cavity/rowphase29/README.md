# Post-hoc n=29: test whether adjacent tilted rows should slide

**The best full-count layout started with locked rows.** Its side is **5.948318737442961**, versus **5.971769657698527** from independently phased rows. The locked result is better than our sealed blind 5.974097883326066, but is still **0.00786862104 above** the 5.9404501164 gate. This is post-hoc diagnostic recovery, not a new blind pass, a better S13 submission, or grounds to transfer to another count.

| Observation | Locked phase | Independent row phases |
|---|---:|---:|
| Best count at the gate before moving legal axis banks, checked on three routes | 26 | 27 |
| Matched full-size 29-square starts | 521 | 521 |
| Best three-route side after shared, unrestricted polish | **5.948318737443** | 5.971769657699 |
| Tilted component at best endpoint | 14 tiles / 20 internal contacts / touches wall | 14 tiles / 21 internal contacts / touches wall |

**What the paired test isolated.** The angle is fixed at −21°; there is no angle sweep. Generate 660 four-corner banks containing 15 axis squares, eight common offsets perpendicular to the tilted rows, and 20 tangential phases over a unit spacing. All 14 candidate tilted tiles lie on numbered rows with one unit of normal spacing. In the control the whole lattice shares the tangential offset. In the experimental arm each occupied row may slide independently.

We select integer-site patterns under *both* policies, then give **both arms exactly the same 14 row/column labels**, bank geometry, initial bearings, and permitted sites. Only tangential registration changes between paired starts. Donor labels are matched once using the n=28 poses plus the entrant; coordinates are independently generated mathematical starts, not reference positions. The optimizer stops reading the S13 source at n=28 square 27. The post-hoc structural hypothesis comes from the earlier unsealed diagnosis, but the n=29 reference is never read by this experiment.

First, maintain equal bearings, giving all axial bank centers freedom and either one shared translation or independent translations along each tilted row. Then release all bearings and centers **identically** in both arms: minimize true intersection area, finish with SAT penetration, and fit all centers with a fixed-bearing LP. Three pinned v20 routes must accept the exact saved CSV for a best result. The preregistered stop allowed no result-conditioned starts or new count when the gate failed.

### Capacity is not the final score

* Of 5,280 numerical bank/normal combinations, **3,080** had mutually compatible fixed axis banks. Free phases increased the sampled capacity on **1,367** of those. Largest numeric capacities on the compatible banks, 26 versus 27, are backed by actual partial CSVs passing all three routes at <5.9404501164. The raw counts on *all* banks were 27 versus 28, but some banks already overlapped; those are not legal fixed-bank capacity witnesses. All claims concern the sampled registers, not a continuous upper bound.
* Among the 521 paired full-size center LPs, the free arm was better on 275, worse on 227, and tied on 19 (10⁻⁶ tolerance). Median free-minus-locked was −0.00000166. That small paired advantage did not produce the strongest endpoint.
* On the eventual winning **locked** input (pair 35), freeing the four rows changed their relative starts by +0.10, −0.35, +0.35 and −0.10. This reduced the initial squared-overlap proxy from 0.26027 to 0.01783. Yet after all constraints were released, the locked path reached **5.94832**, while the same free-phase input reached **5.98454**. A lower initial overlap did not identify the better search basin.
* The locked winner still differs from reference anatomy: all 14 tilted squares retain the same sign of bearing. Its 20 internal tilted contacts do not establish that it has found the reference contact topology. No further search was run.

### Exact micro-control and replay

Take a lower row of three unit squares and an upper row of two. Shifting only the upper row by 0.5 creates **four partial edge contacts**, versus zero at aligned phase. In the staggered layout a cross-row pair has squared center distance 5/4; all squared center distances of the original integer lattice are integers, and global translation/rotation preserves those distances. Thus this cannot be a disguised whole-lattice move. Both exact axis-aligned fixtures are legal on all three v20 routes.

```sh
sh autoresearch/temp8/3body_1/cavity/rowphase29/run.sh submissions/submission_13.csv /tmp/g9-rowphase29 .
```

`phase.cpp` scores the finite registrations and selects patterns; `rowfit.py` runs the controls and 29-square fits. `check.py` independently checks matched-axis positions, equal within-row shifts, no cross-row-normal changes, the full and partial CSVs, contact counts, and paired outcome tally. `registration.json`, `specs.json.gz`, the arm/row receipts, `prefit.json`, and `checks.json` contain the numbers. `best_0.csv` is the locked diagnostic SHA-256 `a4e14dab4e792110f7706d97d095da1f3233f1e063f808c79755b3933da5284f`; `best_1.csv` is free-phase. Generated native binaries and seed arrays are not needed for distribution.

Independent replay matched all validated witnesses and paired structural checks.
