# Historical full-square branch selection: n199's two packings share the same obstruction

**No score offer.** Two complete n199 packings were unusually promising initial conditions: current S13 at **14.614689853283608** and archived S6 at **14.61469119230214** (direct v20, about 0.00000134 longer). Both are legal on all three pinned v20 routes. Yet their differences are not where this packing is constrained. We checked their combined alternate-separation model, not just each geometry separately.

**Direct control versus the proposed branch change.** Match the two n199 configurations under square-box symmetries and a minimum-distance assignment (centers RMS 0.10739; maximum 0.75285). With signed SAT gap <0.012, their tile-pair contact graphs have 540 and 579 edges with 519 in common: 81 appear in only one. Each packing on its own has a near-incumbent signed-separator bound. The experimental relaxation instead preserves *only separating directions valid in both configurations*. Of 1,538 local pair relations, 1,523 accept the S13 direction in both and another 13 accept the S6 direction in both. For the two others, IDs (106,147) and (160,185), we drop the relation altogether. This is more permissive than trying any of the four combinations of their observed directions, both original controls included.

**Result:** even dropping those two collision constraints, just **28 shared signed pair inequalities plus five walls** force side **≥14.6146898530739** for unrestricted centers and bearings (stated for the rationalized directions). On both real layouts all 28 pairs are extremely near those same contacts: signed gaps within about 10⁻⁷. Granting *every* retained pair 2.0042×10⁻⁸ slack for the membership test and direction rounding still leaves a rigorous lower bound **≥14.61468958629**, above the **14.614589853283608** target. Reducing side by 0.0001 requires violating at least one of the shared signed inequalities by roughly 7.5×10⁻⁶; removing both disagreeing relationships is not enough. A different signed separation need not remove a physical contact, and this is not a global lower bound for n199. In particular this negative result does not exclude floating-point-scale strict differences. Per the prespecified stop, no numerical compaction of provably closed branches was run.

## Why these seeds?

We screened n=155,199,264,266,271,272 for substantial numeric gaps among accessible mid-sized targets, against S1–S6 and the Temp 6 artifact. Only owner-repository square coordinates were read. Retain groups within 0.12 side of S13, require D4-matched center RMS ≥0.025 and at least four changed near-contacts, and deduplicate numerically equivalent archived layouts. Every candidate must be legal through the pinned direct, round-trip and default parser; a documented 3×10⁻⁸ center guard was allowed if necessary.

Eleven distinct archived candidate layouts passed the input checks. Each one's own full-corner, all-bearing shared-support lower bound rules out a 0.0001 improvement without changing its signed relations. There was thus no qualified one-seed compaction to pursue. The n199 S6–S13 pair was separately examined because it combined a substantial geometric difference with an actual, unusually small side difference. The two valid starting layouts are not just relaxed LP solutions. S13's and S6's relevant common directions were checked against both pose arrays.

## Audit

`checks.json` contains 11 independently replayed archive proof comparisons plus the cross-seed n199 proof, rounded-normal guard, threshold, discordant pairs and physical common-plane checks. `bounds.json.gz` and `common_certificate.json` are integer-multiplier witnesses; the arithmetic uses exact squared roots rounded conservatively and Python rationals, following the proof in `../support332/README.md`. `screen.json` records each exclusion, data source, RMS, graph difference, source hashes and scalar results. `seed_*.csv` preserves the accepted original or guarded group bytes. `bridge.json` and the regenerated `bridge.npz` record the paired diagnostic. These calculations are for screening/analysis, not submission.

From the G9 scratch/export root:

```sh
sh research_astra_solver/archive_branch/run.sh . research_astra_solver/archive_branch/replay local_replay
```

Independent full replay regenerated the archive and hybrid proof receipts byte-for-byte, including the 11 exact feasibility rechecks.
