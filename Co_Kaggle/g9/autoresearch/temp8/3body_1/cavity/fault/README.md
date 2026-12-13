# Whole-block slip across a packing fault (n=51)

**Exchanging real contacts was possible; shortening this S13 layout wasn’t.** The incumbent side is 7.690355937288498. The strongest exchanged layout measured 7.690355937294848, about **6.35×10⁻¹² worse**, on all three pinned v20 routes. The strongest layout that actually *kept* a new cross-fault contact after contraction was worse by 0.0552291. Do not submit the CSVs in this directory.

### The experiment

1. Use the complete S13 n=51 donor: 34 axis-aligned squares and 17 at 45°. Its smaller size makes a 0.01-unit hypothetical side gain worth about 0.0014 directly. Give the centers a uniform one-part-per-million expansion for transport clearance. Tiles remain unit size throughout.
2. Split the assembly with a straight fault at 0°, 45°, 90° or 135°. Take each midpoint between neighboring projected center levels, retaining at least eight tiles on **each** side. This produces 62 partitions; the moving banks contain 8–43 tiles. Shift one entire bank normally by just enough for the *projected whole tiles* to clear one another, plus 0.025.
3. From each identical opening, move the bank tangentially by 0 (matched control), ±0.5, ±1 or ±√2. Translate the bank back toward the other bank until first possible contact. Neither bank changes its internal geometry or orientations during this path. The peak required bounding-square side in an exchange ranged from 8.06159 to 9.55322; this is not a small perturbation of a single square.
4. Release **all** centers, retaining original bearings. Use the same three successive fixed-face LP refits in every arm, reselecting separating faces between refits. Check every resulting full-count CSV on the official v20 decimal, pandas round-trip, and pandas default routes. For every raw outcome within 0.000002 of S13, also try tight-clearance refits at 10⁻¹⁰ and 10⁻¹² and keep the best three-route-valid bytes. Only strict official-side improvement on every route counts.

| Real outcome | Count |
|---|---:|
| Completed paths | 434 / 434 (62 no-slip + 372 exchange) |
| Full-count endpoints accepted on all three routes | 434 / 434 |
| Near-incumbent outcomes precision-refitted | 132 |
| Exchanges reaching a new pair of touching opposite-bank tiles | 140 / 372 |
| Exchanges where a new pair remained after refit and was absent in the corresponding no-slip refit | 67 / 372 |
| Exchanges vs matched no-slip, at 10⁻⁸ side tolerance | 0 better, 70 ties, 302 worse |
| Verified narrower-than-S13 groups | **0** |

“Contact” means SAT gap <10⁻⁴ between the same two labeled tiles, rather than a proof that the unlabeled contact graphs are nonisomorphic. The 67 persistence counts use the post-contraction layout before optional precision polish. The best **persistent-contact** witness did not need that optional polish.

### Controls

* **Planted fault:** a full-size nine-square layout made from two interlocking polyominoes with staircase profile [1,1,2]. The same opening without the forced exchange contracts to side **4.0000003**. A one-lattice-step slip then return contracts to **3.0000002**, all tiles present; both pass all three metric routes. Its role is to test escaping a wrong registration, not to improve the known n=9 optimum of 3.
* **Continuous-path check:** the search uses time-interval SAT on each opposite-bank pair, not just endpoint tests. An independent checker treats the swept moving square as a convex hexagon and tests it against the fixed square on the complete 2D separating-axis menu. All **1,302** opening/slip/return segments passed; smallest projected separating margin was 1.61×10⁻⁸. A collision lying strictly between two disjoint endpoints and 120 random comparison segments also passed. These checks use floating arithmetic and explicit clearance, not formal interval certification.
* This finite family has straight cuts, rigid translations, six nonzero offsets and fixed bearings in the contraction phase. Failure does **not** rule out bent faults, rotation, or other n=51 packings.

### Replay

```sh
sh research_astra_solver/fault/run.sh s13.csv research_astra_solver/fault/replay local_replay
```

`fault.py` runs the planted and real cases; `check.py` implements the independent swept-hull check and replays the saved metric inputs. `summary.json` has the S13 hash, winning paths, exact side differences and parser receipts. `checks.json` has the control counts; `control.json` covers the planted case. `runs.json.gz` records each of the 434 paths, including its validated best side and the SHA-256 of those exact bytes. Seven diagnostic CSVs are grouped by name: `control_*.csv` or `n51_*.csv`.

Independent replay reproduced the summary, all verification counts and the exact best exchange CSV bytes.
