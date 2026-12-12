# Mixed-contact topology growth: n37 calibration (stopped before n66)

**The known 37-square motif was not reconstructed inside the required side 6.605.** The best actual reconstruction is **6.66451348**, worse than S13's 6.59861961. The apparent 6.59878 better-looking relaxation is not a packing: 26 actual pairs overlap. No n66 flank, center link, registration, or full production layout was generated. There is no score offer.

### What the proposed growth would have required

In the admitted n37 arrangement the four upright corner banks have 6/3/3/10 units. Two opposing tipped groups have two staggered trains of three units each. Three diagonal links complete the 37. The proposed n66 architecture at side 8.550 was four corner ranks 5/3/3/5 (42 upright), two flanks of two five-unit trains each (20), and four links, exactly 66. Each wall has eight nominal edge slots and .550 left. This inventory is not a spatial fit. For example, two opposite rank-5 corner banks enclose triangles that leave transverse width at most √2(8.55−5) ≈ 5.0205. Even a flush five-unit row close to the observed source bearing would project ~5.044 units across it. True staggering and/or a different bearing would be necessary. Recovering the actual smaller motif before spending work on these flanks was the predeclared gate.

### What the optimizer knew

`extract.py` checks the S13 hash then parses only n37 from the sorted stream; only a hash touches the rest of the file. The official v20 parser admits this source. The extractor publishes **only discrete** bank-rank indices, three bearing class names, train and unit ordering, and the 30 active face constraints touching a non-bank square (ID pair, which signed face). No coordinates, measured numerical bearing, contact lengths, pair gaps, original bounding size or other pair ordering are written into the decoder input. The trusted extractor uses source coordinates to obtain the labels: this is **coordinate-blind decoding, not blind inference of the topology itself**. No target n66 data was accessed. The decoder takes only `symbol37.json`; the full replay copies the script and that JSON to a clean directory without S13 data.

### Matched construction arms

Constant integers rebuild grounded corner ranks. A single unknown positive tilt magnitude supplies opposite signs for both flank groups; the three middle tiles use 45°. With angles fixed, SAT on labeled contacts gives linear inequalities for all free centers and the square box side. Neighboring labels in a row have at least one unit of along-train pitch. The **free** arm can stagger the neighbors sideways; the **rigid** arm sets each train's transverse slip to zero and fixes its pitch to 1.0000003. Both retain identical bearing optimization and incidence labels; this isolates the effect of rigid versus unrestricted row offsets.

Both arms used the same maximum of 25 bearing evaluations, 64 LP calls per bearing (including infeasible partial branches and the initial relaxation), one thread and at most 300 CPU seconds per arm. A seven-point 30–45° coarse bracket and three fixed local-refinement levels require no target bearing. The arm-specific best endpoint determines the next refinement center. At each bearing the first LP enforces bank placements, contacts and walls; if a pair collides, its face-separation alternatives branch. A feasible endpoint need not be the best possible in that angle branch. Padding and a fixed 1.00000004 coordinate dilation harden the output. The score width below always uses actual tile corners.

| Arm | Evaluations / LP calls | Legal 37s | Best physical width |
|---|---:|---:|---:|
| Free stagger | 25 / 1,600 | 0 | none |
| Rigid rows | 25 / 295 | 25 | 6.66451325 raw geometry; 6.66451348 all three routes |
| Admitted S13, comparison only | — | 1 | 6.59861961 |

The best free contact LP reached 6.5987777265 at 42.109375°. Replaying that exact already-tested LP (no new search) shows **26 distinct unencoded overlapping pairs**; worst separating-axis shortfall 1.02331 (IDs 9,36). Five contact inequalities opened by over .01, one by 3.229: enforcing only the correct separating face does not bind neighbors close to one another. The pinned scoring notebook rejected the raw relaxation, independently of the face diagnostic. See `audit.json` for every conflicting pair and for parsed output widths and minimum physical gaps. Best rigid raw/round-trip/default widths differ only in the last decimal places.

**Interpretation:** free placements include the real admitted geometry in spirit, but their larger search tree did not reach a legal endpoint within the predeclared limits. This is not a proof against staggered trains or n66. The rigid reconstruction is an actual 37 but misses the gate by .05951 and the existing solution by .06589. No parameter tuning, extra count, wider box or global solve followed this failure.

### Replay

From this directory:
```sh
sh check.sh ../../../s13.csv ../../../local_replay rebuild
```
Omit `rebuild` for the short diagnostic/physical replay. The full command also recreates both arm logs and the positive CSV in a separate temporary directory and compares bytes. Dependencies: NumPy, SciPy (HiGHS), pandas, mpmath, pinned v20 notebook and S13. No network.

