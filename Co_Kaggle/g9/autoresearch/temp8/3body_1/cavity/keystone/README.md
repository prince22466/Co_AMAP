# n=290 from the larger n=291 donor

**Two distinct results.** Changing which square was discarded and turning two loaded panels did not find a geometrically better packing. Independently reconstructing the *unturned* donor from its algebraic coordinates recovered **4.756×10⁻¹⁴ units** of n=290 side relative to the exact S13 file. This is floating-point-scale clearance recovery, **not competitive progress**. This package evaluates per-size results only; the tiny difference may disappear in the 1,000-size floating-point total.

### 1. Keystone deletion with coherent panel turns: negative

* The preflight tried every single-square deletion of S13 n=152 and n=291, refitting every remaining center within ±0.40 on each axis, keeping bearings and selected separating faces. None of the 443 deletions released the box. n=152 starts 0.007843 above n=151; n=291 starts tied with n=290. We selected the tied donor: its 50 tilted squares comprise two separately connected 25-square panels.
* Rotate each entire panel about its own centroid (centers and bearings), allowing same-direction, counter-rotating and single-panel turns of 3°, 12°, and 24°. For each of 25 bearing configurations, delete **each of the 291 tiles** and minimize side with all remaining centers free in ±0.80 boxes. We generate a separating face for each close pair from that rotated start. This is a fresh registration followed by contraction, not a claim that the intermediate turn was collision-free.
* All **7,275** restricted LPs returned solutions. Each angle configuration’s strongest deletion received a three-parser replay, including tight-clearance refits. Strongest nonzero turn: side **17.5927936610384**. Best deletion plus translations alone: **17.53553390594898**. Neither beats exact S13 at **17.53553390593281816**. These are finite angle/face/translation restrictions, not a proof over all rotations or movable contact branches.
* Two planted full-size controls isolate the mechanism. In the 7→6, two-row fixture every rigid deletion leaves side 4; only deleting an interior square of the crowded row lets free-center compaction recover side 3. In the 5→4 panel fixture, deletion without turning stays above 2.76, whereas turning without deleting cannot reach 2.1 (five unit-square areas exceed 2.1²). The joint turn/deletion reaches 2.00000001. Exact control CSVs and v20 checks are included.

### 2. Same donor, algebraic coordinates: strict precision-only offer

Independently of the angle search, delete donor tile 0 and recover its unturned coordinates by matching aligned values to `i/2 + j√2/4`; all matches were within 1.42×10⁻¹¹. Center the template, retain small positive spacing, and serialize. Of 15 spacing/decimal-place combinations, 12 passed all routes. The strongest uses 2×10⁻¹⁵ center dilation and 16 decimal places.

| What was measured | S13 n=290 | Reconstructed n=290 |
|---|---:|---:|
| Exact CSV side | 17.535533905932818160 | 17.535533905932770600 |
| Pandas round-trip side | 17.535533905932818160 | 17.535533905932770000 |
| Pandas default side | Rejected for overlap | 17.535533905932770000 |
| Exact per-size v20 score | 0.02972200695493954 | 0.029722006954936653 |

Do not interpret the source's default-parser rejection as an official Kaggle rejection; S13's original bytes pass exact evaluation. Compare the candidate to that exact source, not to the penalized default parse. The offer is `n290_algebraic_offer.csv`, SHA-256 `afa0f7a3fdc0bc7d0835b841e3f978e50d4b8a29048da5ff094819bad097b0b8`. Source whole S13 SHA-256 `ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616`.

**Independent geometric proof:** for all 41,905 pairs on each parsed representation, bound sines/cosines of exact decimal bearings by adjacent rational Taylor sums; round square support radii outward to the 10⁻³⁶ grid. Require strictly positive integer separation on at least one of the four normals `(1,0), (0,1), (1,1), (1,-1)`. The worst lower bound in these unnormalized projections is +2×10⁻¹⁵ on exact input and +4.68799×10⁻¹⁶ after default parsing. Compared to the corresponding retained n=291 source squares, after aligning one reference center the largest coordinate change is **1.41295×10⁻¹¹**; the maximum bearing change is **9.62×10⁻¹⁸ rad**. This is the same geometric pattern rendered more precisely, not a newly discovered style of packing.

### Reproduce

```sh
sh research_astra_solver/keystone/run.sh s13.csv research_astra_solver/keystone/replay local_replay
```

* Deletion/rotation: `unload.py`, `panels.py`, `controls.json`, `panel_control.json`, `screen.json`, `angles.json.gz`, `summary.json`, `positive_control.csv`, `panel_control.csv`, and the two `n290_delete_center_only.csv` / `n290_rotated.csv` diagnostics.
* Precision only: `algebra.py`, `algebra.json`, `n290_algebraic_offer.csv`. The rotated diagnostic CSV is not the offer.
* Independent audit: `check.py` and `checks.json`. To replay the proof without rerunning the 7,275 LPs, use the same PYTHONPATH as `run.sh` and execute `python research_astra_solver/keystone/check.py s13.csv research_astra_solver/keystone`.

Independent exact v20 replay used all 559 original groups and replaced only n=290's score: ordered sum and compensated sum both change from 22.077132078057012 to 22.077132078057010 (1 double-precision ULP; always 22.077132 at six decimals). The receipt is not an assembled or promoted S14 candidate. The one-group candidate bytes and exact all-pair check replayed identically.
