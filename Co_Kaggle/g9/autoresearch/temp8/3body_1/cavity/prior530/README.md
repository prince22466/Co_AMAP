# n530: do contact relationships transfer without copying coordinates?

**They helped this reconstruction, but not the score.** An early contact prior fitted from two smaller packings produced a legal 530-square side of **23.55683196943217**, versus **23.73521827711099** on the identical clean start without that prior. S13 already packs 530 in **23.52533881463019**, so the best new geometry is **0.03149315480 wider**. No submission offer.

| Legal full-count endpoint | Learned contact prior | No added contact prior |
|---|---:|---:|
| Clean symbolic seed, first hard fit | 23.62352113 | 23.98667390 |
| Shared perturbed seed, first hard fit | 23.99285730 | 24.73783058 |
| Clean seed, same final all-angle/center polish | **23.55683197** | **23.73521828** |
| Real pair contacts within 0.00001 after polish | 739 / 1,070 | 597 / 1,070 |
| Of those involving a new frame tile | 91 / 172 | 79 / 172 |

**Scope of the transfer:** all eight shared, supported role bins describe *two roughly axial tiles* in different compass directions. The tilted grains in n442 and n485 have opposite signs of bearing; their unmirrored role labels did not match. This experiment provides **no evidence** of transferring that oblique contact network. It also does not isolate fitted role weights from a generic attraction between axial neighbors, or establish that a different count would benefit.

## From symbolic input to legal squares

1. **Pick the count without opening target geometry for initialization.** The n530 S13 entry has a 0.009251 archived *scalar-only* gap. n485 (22.52533881463071) plus one ordinary frame lands essentially at S13; n442 (21.52545757355557) plus two is only 0.00011876 wider. These facts give a high-density family and benchmark, not an offer. The ordinary frame operation alone would not beat the incumbent.
2. **Freeze the coordinate-free input.** n442 and n485 contribute a quantized bearing label (7.5° bins modulo 90°); ordered labels near each wall; adjacency of pairs within 1.70 widths; an 8-way center direction; and a bit for near-contact (physical SAT gap below 0.012). Also count contacts/eligible neighbors per directed bearing-class/compass bin. Edges have **no** exported lengths, projections, offsets, coordinates, or exact bearings. `symbolic.json` SHA-256: `f93e0d82d08fe3060559eaa2abec48ea97fa5bec6d8f9ae7a95be882300a77d8`. The two search programs take this JSON/output folder, not the S13 CSV. n530 poses are not inputs to either.
3. **Make the full layout from new coordinates.** Use a sparse least-squares embedding of the n485 graph, with unit-square support along each symbolic compass direction, zero nominal tangential displacement and evenly spaced wall-order anchors. Generate 23 bottom + 22 right positions independently from straight frame formulas (530 total). The earlier exact centers are never reinstated. Both arms share exactly this coarse topology and bearing seed: “no prior” disables only the *additional* contact-frequency attraction, not the base graph embedding.
4. **Train/apply the early contact prior.** Fit smoothed contact probabilities from both lower groups; require ≥5 observations in each and both directional frequencies ≥0.64. This leaves 8 axial bins. On the clean new seed there are 1,070 qualifying pairs, including 172 involving the generated frame. During the first two SAT fit stages (nominal caps 190/180, actual always 191/181 on both arms), add a weighted one-sided attraction on separated role pairs. Remove it completely in stage three (261 evaluations). The perturbed start uses identical position/angle perturbations in both arms. All four hard, full-square endpoints get their own three-route score. No hard attraction constrains any accepted endpoint.
5. **See if the effect survives.** The clean partners each receive the same 23 angular/center trust steps with no prior, hard physical separation LPs and non-worsening acceptance. In the first clean hard fits, only 514 vs 509 of the predicted pairs were genuinely tight; after the matched free finish, 739 vs 597 are tight. At the looser 0.01 cutoff the finished counts are 846 vs 700, including 123 vs 90 frame edges. Thus the effect persisted and became more visible during free compaction. These are geometric SAT contacts, which can include corner contact, not just face-sharing supports. The final **0.17838631** side advantage over control is not a gain over S13.

## Verification and replay

All six saved full-count outputs pass the pinned v20 decimal, pandas round-trip, and pandas default routes. Raw **S13** itself passes decimal and round-trip at exactly **23.52533881463019406166026577085062286285659838670459** but the default pandas reconstruction rejects the group for certified overlap. The comparison above uses the **accepted original**, never the more favorable fallback.

From the G9 scratch/export checkout:

```sh
d=research_astra_solver
sh "$d/prior530/run.sh" s13.csv "$d/prior530/replay" local_replay
```

To recheck saved pose bytes and actual role retention without optimizing:

```sh
d=research_astra_solver
PYTHONPATH="local_replay:seam:$d:$d/compact:$d/orbits" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$d/prior530/check.py" s13.csv "$d/prior530"
```

`export.py` is the symbolic encoder. `fit.py` reads only the resulting JSON for fitting; `finish.py` reads the saved clean pair and JSON. `arm_*.json` record common start hashes and actual evaluation counts; `finish_*.json` contain the full trust path. `checks.json` independently recomputes all transport outcomes, exact comparison, fitted role counts and artifact hashes. Keep existing siblings `corner456/bevel.cpp`, `orbits/slp.py` and their helpers; `loss.so` is host-local and not a deliverable. No uploads, new counts or widened sweep.
