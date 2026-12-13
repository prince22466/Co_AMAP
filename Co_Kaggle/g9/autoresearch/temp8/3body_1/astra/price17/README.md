# New separation directions helped one of three full 17-tile packings

**Calibration gate missed: one paired win, two ties.** The lookahead approach beat both its own shared starting fit and the competing geometric rule by at least .005 only on seed 742. All three reached 4.84, but so did every shared starting fit. Best side **4.707107293318583** remains .03157720 above S13's 4.67553009360 benchmark. No competition gain, upload or scale-up.

## Which change actually helped?

All three saved input fields gave **4.949992**. Values below are the worst accepted v20 side over literal decimal, pandas round-trip and pandas default routes. Lower is better. The baseline uses the better of center fit alone and center fit with all 17 bearings reselected under the same one original separating direction per pair.

| Cold Fourier seed | Center fit only | Common baseline | Geometric choice | Lookahead | Lookahead over control |
|---:|---:|---:|---:|---:|---:|
| 742 | 4.753237894006641 | 4.751971336986667 | 4.728640637692565 | 4.720960338294894 | .007680299397671 |
| 743 | 4.707107293318583 | 4.707107293318583 | 4.707107293318583 | 4.707107293318583 | 0 |
| 744 | 4.816362022130928 | 4.707107293318583 | 4.707107293318583 | 4.707107293318583 | 0 |

- Seed 742 lookahead saved .031010998691773 over baseline. At its endpoint the original signed normal on pair (6,9), index 16, **fails by .150770207** and the replacement, index 11, clears by ~1.5e-7. The geometric control also switched a necessary plane: (1,15) changed 31→0; the old direction fails by .195090175. These results rule out retaining the original constraint at those actual endpoints, not other possible planes. The lookahead result already attained 4.72096034 at round 2; a later last-decimal improvement selected the round-6 file.
- The other two starts got the same score with neither change. Their final file hashes per arm are identical **within seed**, not between seeds. Seed 744's large early gain came from the common bearing optimization, not the proposed lookahead.

## The paired test

[Plan](PLAN.md) and [code freeze](freeze.sha256), board f6afd8c6. Only the three archived cold-field groups and a scalar S13 benchmark were used. At each step every pair of physical squares keeps a signed separating direction u, its position free. In the chosen orientation each square contributes half the sum of absolute projections of its two edge vectors onto u. For angular label kπ/16 (k=0…7), a precomputed eight-element table gives that support. A binary one-hot choice per square selects one support vector consistently across the entire layout. Pair normals mπ/16 (m=0…31) are not assumed to be either tile's face. The fixed-direction condition suffices to separate but can exclude legal packings.

Each round uses the active pressure from each arm's last fixed-label center LP. The arms combine suggested new directions, excluding those already available on either side. **Both price the identical eight proposals**, changing a single selected direction per trial, with their own current hard orientations and other signed directions. Lookahead admits the two giving the best predicted side. The geometric control ignores those predicted sides and admits the two with the smallest separation deficit at its current centers. Different states can yield different prices for the same proposal. All admitted options accumulate, used or not. Each arm then chooses all bearings and available pair labels jointly, followed by one center LP for its choices; only an improved, verified endpoint can replace the current one.

Selections differed in **15/18** rounds: 6, 4 and 5 of six for seeds 742, 743 and 744. No unequal proposal counts, fallback expansions or missed pricing LPs. Three shared starting LPs, three shared bearing MILPs, and six rounds per seed per arm. Each arm used 144 pricing LPs and 18 MILPs with exactly one hard LP check per MILP. Recorded CPU seconds: pricing .231 vs .228 and MILP/model setup 2.401 vs 3.807 (lookahead vs geometric). Node totals: 483 vs 220, plus 3 for shared fits. All 39 MILPs returned solver status optimal **only in their finite available bearing/plane libraries**, under the numerical tolerances. Maximum 242 nodes of 512, one second allowed per MILP. Entire calibration about 7.90 process CPU seconds, under 75. No unrestricted optimum is asserted.

## Frozen evidence

- [Source checks](out/admission.json), [shared fits](out/baseline.json), [all menus, prices, selections, duals, node counts, timings, file hashes, v20 outputs](out/result.json).
- Exact endpoints: 742 [lookahead](out/s0_r5_a0.csv), [control](out/s0_r0_a1.csv); 743 [both](out/direct1.csv); 744 [both](out/base2.csv).
- [Static audit](out/audit.json): all 45 checked groups on all three routes; independent 65-digit projections on all 136 selected pair planes each, label eligibility, common candidate lists, recorded ranking decisions, incumbent retention and final gate. Does not repeat optimizers or independently establish MILP optimality. Original triple-only CSVs remain intact in out/original*.csv; corresponding input*.csv add identifiers in source row order.

Replay saved outputs without optimization from this folder, with the original adjacent verification modules:

    sha256sum -c checksums.txt
    ./run.sh out audit
