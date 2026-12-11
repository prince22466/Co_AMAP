# Can an uphill contact-graph walk escape n=132?

**It escaped the starting graph, not the starting score.** Four matched walks from S13 n=132 accepted 45 legal changes of the physical contact graph, including 20 uphill moves. One walk later won back 0.31630 units of side from a prior high, but none finished or visited a proposal below the original **11.976048383603418**. The preserved S13 start remains best. No offer or submission.

| n=132 | Monotone | Graph-diverse uphill |
|---|---:|---:|
| Identical pre-generated moves / center LP solves | 48 / 96 | 48 / 96 |
| Proposed full-count states accepted by all three v20 parser routes | 48 | 48 |
| Transitions accepted by the walk | 0 | 45 |
| Accepted uphill transitions | 0 | 20 |
| Best *proposed* side before precision polish (excluding start) | 11.976048490193 | 12.009900777972 |
| Largest accepted loss relative to original | 0 | 1.090808017516 |

An end-only tight-clearance refit was applied identically to all proposals within 0.000002 of S13. Three monotone visits (two distinct inputs) qualified, zero uphill-arm visits qualified. The best replay was **11.976048383614096**, still **1.07×10⁻¹¹ worse** than S13. This post-check did not influence the search path.

### Why these are actual changes of contacts

* Each move redocks one selected tile at a different face/corner offset of a nearby tile, possibly changing its bearing. Release **all** centers and minimize side twice, reselecting separating faces between the two LPs. Each LP includes every tile pair and has **no displacement cap**. Its result minimizes side for the selected signed faces and fixed bearings. This is a branch optimum, **not** a proof of local optimality over unrestricted bearings or different signed faces. Redocking is a proposal; only the full legal refit is a chain node. We do not claim collision-free continuous motion between nodes.
* Require at least one old contact (SAT gap <10⁻⁵) to open by >0.025, and at least one formerly open pair (>0.025) to become a contact. Also require a new, tile-ID-independent fingerprint from three iterations of graph neighbor-color refinement. A mere switch of SAT separating-axis label cannot count. Distinct fingerprints imply the physical adjacency graphs changed; equal fingerprints can miss a change.
* Each of four twelve-move tapes starts at S13. Select four separated orientation interfaces, then follow a local cycle of nearby tiles attempting to redock into a preceding vacancy. Select all tile IDs, anchor IDs, faces, bearing choices, and offsets from the original geometry **before either arm runs**. The two arms use identical tapes, restarts, feasibility/precision checks and two LP calls per move. The fixed tape SHA-256 is `313386e3a79b6f3a072e1949520228d9d832591fe997baa009cff709d3058413`.
* Both arms admit a lower side, and a new contact graph within 10⁻⁶ of the current side. Only the uphill arm may accept a novel graph with a longer side, capped at original side +1.25. Only states accepted by the pinned v20 decimal, round-trip and default parser routes can seed another move. 17-significant-digit coordinates round-trip binary64; the next proposal reads the certified bytes, not a separately rounded fit.

### Planted gate

A five-square trap is separate from the real donor. Both arms are offered the **same two** redockings, with no reset. Monotone stays at **3.00000002**. The uphill arm accepts **3.41421358** (four old pair contacts open, one new pair touches), then reaches **2.76776697**. Both endpoints are legal on all three routes; the favorable result requires accepting and extending the first, worse state. This demonstrates the mechanism, not the known optimum for five squares. The fixture was selected from a bounded synthetic menu before the real transfer; it is not a blind success rate.

### Receipts / replay

```sh
sh research_astra_solver/chain/run.sh s13.csv research_astra_solver/chain/replay local_replay
```

* `walk.py`: all-pair center LP, redocking and graph acceptance; `transfer_chain.py`: matched tapes, control, and transfer; `check.py`: independent projection of the four physical vertices, all 96 graph decisions, exact-byte hashes and v20 replays.
* `fixture_tape.json` is the frozen planted start and tape. `control.json` and `control_*.csv` contain its outcomes. `find_fixture.py` is the optional synthetic derivation, not part of scored replay.
* `summary.json`, `precision.json`, `checks.json`: results. `tapes.json`, `walks.json`: every requested transition and its checked physical-contact counts. `nodes.json.gz`: all 84 distinct real proposal CSVs keyed by hash. Nothing is submitted to Kaggle or downloaded from external packing-solution sites.

Independent replay reproduced the compressed node bytes, summary and verification counts exactly.
