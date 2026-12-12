# n332: one support tree was not the whole obstacle

**No score gain. At least six signed pair separations must change for a practical improvement.** Each of the 32 pair inequalities in the first certificate was dropped in turn. All 32 single deletions still had an alternative exact obstruction at essentially S13's side. Repeated cut discovery collected **113 distinct support sets**. For every one, an integer/rational verifier establishes a lower side above **18.73945551127** if its signed separations remain. The weakest bound is still **18.73945551054** if we also allow for rounding each normal to 10⁻¹² per component (for challengers of side ≤20). The aim was 18.739305512, against S13's 18.739455512003616.

### Six necessary, sixteen tried

A legal challenger below these thresholds must violate a signed tile-pair inequality in **every** one of the 113 certificates; a legal box cannot violate the wall inequalities. Removing dominated cover masks leaves 29 masks from the 475 distinct tile pairs in the certificates. An independent exhaustive, memoized hitting-set check proves that no five cover the collection and that six suffice to hit **this finite collection**. It does not prove that six changes yield a legal packing, or even that no further certificate survives a particular choice of six. Nor must six *physical adjacencies* disappear: a pair can keep touching after changing its separating direction.

The smallest set found that also opened the full shared-orientation LP had **16 pair inequalities**, and was *inclusion-minimal*: for each of the 16, restoring just that inequality, while the other 15 remain dropped, reactivates a saved certificate. Deleting all 16 gives a numerical center/support-mixture LP of **18.7392387324**. That is a relaxation allowing the selected pairs to overlap, not a 332-square layout. The minimum cardinality that opens the full LP is bounded here between 6 and 16, not established exactly.

### Physically enforcing the switches

For the selected 16 pairs, require the original signed projection to overlap by at least 0.003 while a **different signed full-square separating plane** must have positive clearance. Candidate planes differed by at least 12° (the first-choice alternatives each differed by at least 15°). Other pair collisions and wall boundaries stayed enforced. The control changed 16 other pairs, chosen to match starting projected deficits, alternative angles, center distances and axial/tilted incidence; it hits none of the 113 original certificates. Each arm gets the same five joint replacement patterns, fixed-bearing and finite bearing-menu fits, and time caps. Hard center refits at the actual chosen bearings and v20 checks were required before accepting any reported endpoint.

| Result | Targeted 16 | Matched decoy 16 |
|---|---:|---:|
| Tested joint replacement patterns | 5 | 5 |
| Actual legal full-count changed endpoints, all three routes | 5 | 5 |
| Best verified side | 19.1865079411 | 19.1074490905 |
| Worst-case lower bound, across all 5 replacements, arbitrary bearings | ≥18.8982712582 | ≥18.8865370310 |

The fixed-bearing models were infeasible within the specified motion/box window. Finite orientation menus gave real changed packings; four targeted and five decoy MIPs reached their time caps with feasible incumbents, and one targeted was solved to the configured gap. Importantly, the negative conclusion for **these particular replacement directions** does not rely on time limits, angular menus or narrow motion budgets: new exact dual certificates close all ten even at arbitrary bearings and arbitrary center coordinates in the box. Neither the 16 selected pairs nor all other replacement directions are globally excluded.

### Reproduce and inspect

```sh
sh research_astra_solver/branch332/run.sh s13.csv research_astra_solver/branch332/replay local_replay
```

`selection.json` contains all singleton and hitting-set trials, chosen/decoy sets and replacement normals; `trees.json.gz` holds the 113 integer-multiplier witnesses. `branch_proofs_{0,1}.json.gz` hold the additional 10 proofs. `audit.py` / `audit.json` check their rational support sums and independently verify the minimum hitting number. `margins.py` / `margins.json` propagate direction-rounding uncertainty. `arm_{0,1}.json` record statuses, switched support gaps and pinned v20 receipts; only strongest endpoint CSVs are retained. Because the feasible MIPs use short wall-clock caps, their timing and best incumbent may vary across machines; the saved rational certificates and fixed CSV bytes independently replay without those timed searches. No external coordinates or submission.

Independent replay matched all saved integer/rational certificates, hitting-set minimum and verified endpoints.
