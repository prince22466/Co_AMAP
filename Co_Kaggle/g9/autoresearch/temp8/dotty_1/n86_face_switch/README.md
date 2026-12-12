# n86 signed-face switch preflight

**No physical 85- or 86-unit precursor at side 9.815535407, no fitter escalation, no score gain.** Controls and tests use owned S13 n86 only, with each original bearing kept and every center, including exterior ones, permitted independently to move ±0.34 per coordinate. All 26 stress-certificate labels were kept; an n85 variant removes only a preregistered neighboring nonstress label. All requested old signed SAT axes are made genuinely inactive (negative gap ≤−0.001), and nominated alternatives are explicitly enforced as true separating directions, not deleted stress rows.

The whole-layout feasibility systems carry one selected physical separator per sufficiently nearby pair. At up to 18 nearby shell contacts the model may choose from distinct signed alternatives. Distant pairs are impossible to collide by the Euclidean displacement cap. For each of four registered signatures, the matched decoy has the same number of events and available numerical budget, uses nonstress pair interfaces and balances old/new angle, penetration and geometry via assignment. The uncommon two-tilt near-aligned alternative in the north fork had no equally aligned nonstress match; this discrepancy is recorded rather than hidden.

| Fixed-sided test | Attempted | Hard feasible |
| --- | ---: | ---: |
| Target width, global old graph | 1 | 0 |
| Target width, only forced events; others keep old faces | 8 | 0 |
| Target width, events plus optional companion shell, 85–86 kept | 16 | 0 |
| +0.050 side, corresponding optional shell bounds, 86 kept | 8 | 0 |
| +0.0001 over incumbent, unchanged separator graph | 1 | 1 |

The whole-system negatives are solver results for the tested finite branches, not a proof of infeasibility for other branches, rotations or n86 generally. The nonlinear/full fitter was never launched. The only persisted packing is the unchanged separator graph calibration at exact side 9.820634407496751 (all four pinned v20 parsers).

Closest stress **invalid** projection, with 85 material labels retained (only label 80 omitted), moves 54 centers >0.05 and physically switches both 23–24 and 78–79. It still overlaps by **0.007708160476239** on true pair SAT, versus **0.015869351023777** for its matched invalid projection. These are relaxed diagnostics with old background constraints, not packings or width/score improvements.

An independent three-unit certificate rules out the prescribed double change at 72–75 and 72–74 on this displacement box, before considering the other labels or any background contact. On every one of the true axes of 74–75, maximizing its outward projection and auditing the dual-plus-box-residual upper bound leaves the best signed gap **≤−0.685548242585828**. The matched nonstress three-label check does not have this local contradiction (best signed gap upper +1.5429442633, by itself not whole packing feasibility). The specific displacement limits, frozen bearings, inactive old separators, and nominated new signed separators matter.

Replay from `Co_Kaggle/g9` (two workers, pinned v20 evaluator):
```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=/tmp/n86-face-replay
python -m autoresearch.temp8.dotty_1.n86_face_switch.branch submission_13.csv "$D"
python -m autoresearch.temp8.dotty_1.n86_face_switch.triangle submission_13.csv "$D/triangle.json"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
diff -qr autoresearch/temp8/dotty_1/n86_face_switch/run "$D"
```

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xzf autoresearch/temp8/dotty_1/check_0643/n86-topology-evidence.tar.gz -C autoresearch/temp8`. Archive SHA-256 `2e2db9358f6c3e582a2efd2aff1de79f44f519b86976af0fc82a0498d3150511`.
