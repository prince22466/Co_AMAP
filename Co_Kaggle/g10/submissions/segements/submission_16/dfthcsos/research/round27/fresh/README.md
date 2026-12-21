# Round 27: joint physical adaptation and paired upper pages

**Research only.** This is the pinned FeMoCo instance, original angle-word mapping, unchanged chemistry/resource APIs, and no submission or new verifier score. The target E1 and E2 each independently remain 0.020 Ha. The first +3× budget is 691,620,776.85 in `lambda_eff × T × Q`; the 30× goal has a much lower budget. Never report a conditional ratio as a verified speedup.

## Compared chemistry paths

From the exact Round 26 normalized R33/B59/C28 seed (E2 0.177666384), the existing positive-residual initializer with three identical coefficient refits gives:

| Result | Real decoded E2 (Ha) | Unrestricted physical-row union floor (Ha) |
| --- | ---: | ---: |
| R33 refit-only | 0.177386071 | 0.065115027 |
| R34 add one group | 0.173638705 | 0.060065515 |
| R35 add two groups | 0.171640818 | 0.056222309 |
| R36 add three groups | 0.170240984 | 0.053570260 |
| R35 matched pair ref + fixed words | 0.170858573 | 0.056222309 |
| R35 metric adaptation of **old and new** rows | **0.166755555** | 0.056192527 |
| R35 same metric adaptation and enabled ownership exchanges | 0.166755555 | 0.056192527 |
| R36 from joint projection pool, fresh-only | 0.170571114 | **0.051603656** |
| R36 projected pool, 17 copied old anchors per fresh group | 0.169608014 | 0.053562096 |

The R35 comparison starts at the same initialized R35 table and visits the same fixed old/new group order with the same final three coefficient refits. For each of six old/new pairs, the swap arm projects the pair's exact residual into its combined physical basis and compares matched rank-28 PSD fits. The shortlist includes single- and multi-row trades; the physical layer then uses the existing quantized metric retraction in both adaptive arms. **All 104 proposed exchanges lost to the no-exchange local profile**; the two adaptive archives are byte-identical. The measured 2.40% gain over the matched frozen-word control is from adapting geometries, not transfer of ownership.

The separate R36 bridge starts from the same R33 seed and three fixed 12-ray spectral prefixes. Its new pool combines original positive-residual rays and physical eigendirections of joint complement modes from the quota screen. A shortlisted candidate is accepted by the exact compressed PSD objective, not the relaxed span score. The matched anchor arm interleaves 42 fresh and 17 old words per group, allowing cross-block fitting of new rays with existing ones. It beats fresh-only pursuit by 0.56% despite a worse unrestricted span floor, but does **not** beat the adapted R35 fit. Global span alone is not a quality ranking for an actual grouped factorization.

## Paired upper-sheet lookup

Lower addresses retain the prior disjoint compiler. The sparse upper 64-row pages share address-equality prefixes within the same workspace cap. On each disjoint page family, exact output basis elimination and GF(2) rank decomposition yield mixed low/page products. A pair of mixed products uses one Toffoli with algebraic pure-low and pure-page corrections; products of page predicates are evaluated by intersection because different page predicates are mutually exclusive. Prefixes and work are uncomputed. This is a true XOR oracle, including invalid padded addresses; no verifier setting or checked input is changed.

Identical normalized R35 input table, stock disjoint vs paired: **10,438 → 9,946 angle Toffoli/pass** at the same 122 peak angle qubits and 393 scored qubits. The paired oracle passed **491,520** independent dirty-target, padded-address, forward/XOR/undo checks; the stock comparison here is resource-only, with an earlier disjoint implementation already independently checked. The static layout sweep reproduced each of the 15 emitted batch counts, then screened (J=3,4,5,6,7) and bank sizes; `J=5, L=6, K=1` was lowest cost on the matched table. The previous R38 static table gains a lambda allowance of 60.2417 vs about 57.84 under the earlier disjoint circuit; that static figure alone does not demonstrate physical R38 feasibility.

## Physically normalized R35 result

After one-body offset/lattice refinement (the two-body table and E2 are unchanged):

- E1 **0.01714889775 Ha**, E2 **0.16675555480 Ha**; E2 **fails**.
- Raw Λ **338.67337565**, gap **5.45399980 Ha**, effective λ **60.53513799**; gap in domain.
- **9,958** angle T/pass, **27,158** total T, **122** peak angle qubits, **393** scored Q; unchanged resource API agreed.
- **491,520** independent dirty/padded XOR and undo checks.
- Exact pre-rejection cost **646,097,218.07**, under the 691,620,776.85 budget. This is merely 5.1936× *if* E2 were valid; it is not a score.
- Final archive SHA-256 `20b7dc5c2faec247da0e32ff2bb391a8cbfcd1834a12bae4edec30f8f5b01a49`.

## Reproduction

Use single-threaded NumPy/SciPy/BLAS, the repository's fixed FCIDUMP and Submission 14 archive `$S14`, and the modules from the earlier FeMoCo research directories on `PYTHONPATH` (`quantized_pursuit`, `teacher_union`, `wave_profile`, `spectral_bank`, `donor_reallocation`, `lcu_rotate`, `prefix_dfs`, `compact_qrom`). Start with the R26 normalized archive `$R26_SEED`, SHA-256 `e708f2a3943502ae26e557e5cde82174653ed8ceae86187babe0354a6ca7ba87`. Define `$OLD_FRESH`, `$PROFILE`, `$ONEBODY` as the earlier research directories containing `add_group.py`, `normalize_light.py`, and `polish_e1.py`, and `$O` as a new output root. Paths in the commands are outputs unless otherwise named:

```bash
python test_joint_reassign.py
python test_paired_pages.py
python "$OLD_FRESH/add_group.py" "$S14" "$R26_SEED" "$O/append" \
  --steps 3 --extra 3 --seed-sha e708f2a3943502ae26e557e5cde82174653ed8ceae86187babe0354a6ca7ba87
python joint_reassign.py "$S14" "$O/append/R35.npz" "$O/geometry" --steps 40 --sweeps 3
python - "$O" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
a=json.loads((p/"geometry"/"receipt.json").read_text())["arms"]["adapt"]
(p/"normalize-input.json").write_text(json.dumps({"arms":{"adapt":{
    "output_sha256":a["archive_sha256"],"E2_Ha":a["E2_Ha"]}}}))
PY
python "$PROFILE/normalize_light.py" "$O/geometry/adapt.npz" "$O/normalize-input.json" adapt "$O/normalized"
python "$OLD_FRESH/disjoint_pages.py" "$O/normalized/chart.npz" "$O/stock" --no-dirty
python paired_pages.py "$O/normalized/chart.npz" "$O/paired"
python paired_price.py "$O/normalized/chart.npz" "$O/price.json" --verify "$O/paired/receipt.json"
python "$ONEBODY/polish_e1.py" "$O/normalized/chart.npz" "$O/polish" --arms alternating \
  --iterations 32 --rounds 18 --max-cost-product 10770000 --stop-at-E1 .0175
python paired_pages.py "$O/polish/alternating.npz" "$O/exact"
```

Generate the full quota-pool receipt (with physical **from_joint_modes** word tables; the compact published JSON omits them) using `pool_screen.py` from the quota lane. Then run `python bridge_groups.py "$S14" "$R26_SEED" "$O/append/R36.npz" "$QUOTA_FULL_RECEIPT" "$O/bridge" --anchors 0 17`. The bridge uses only that fixed-target mode pool, not the separately logged donor arm.

Receipts are text; no generated circuits, candidate weights, or FCIDUMP are included.

## R38 extension and fixed-chart cross-block bound

Adding another three positive-residual groups to the adapted R35 archive followed by the same controlled retraction, now treating the 35 inherited groups as old, gives:

| R38/B59/C28 arm | Exact decoded E2 (Ha) | Unrestricted union floor (Ha) |
| --- | ---: | ---: |
| Appended control (three ordinary coefficient refits) | 0.162994754 | 0.047002042 |
| Frozen words, matched old/new pair and group refits | 0.162155302 | 0.047002042 |
| Joint old/new metric adaptation | **0.158446635** | **0.046373455** |

The 2.29% improvement over matched fixed words does not bridge the chemistry gate. The R38 archive's usable span is still insufficient. Moreover, after partitioning alternating groups into two banks, each candidate PSD sum lives in the two physical bank spans. An exact cross block between directions orthogonal to opposite banks must be identically zero for any sum of bank-supported fits. A numerically checked cross-block residual is about **0.02202 Ha**, independent of the **0.04637 Ha** outside-span residual; combining the orthogonal inside/outside constraints yields a **0.05134 Ha** lower bound on this fixed grouping. The calculation bounds measured subspace leakage using a PSD trace envelope and has a known-answer three-coordinate fixture. This is not a bound after moving rays or repartitioning group memberships.

Continue reproduction with the same inputs and paths:

```bash
python "$OLD_FRESH/add_group.py" "$S14" "$O/geometry/adapt.npz" "$O/append38" \
  --steps 3 --extra 3 --only-final \
  --seed-sha 0d7a3ee604f4a879972782e91d22d086f509786f31f1e1296d995759e53803e0
python joint_reassign.py "$S14" "$O/append38/R38.npz" "$O/geometry38" \
  --old-groups 35 --steps 40 --sweeps 3 --arms fixed adapt
python cross_group_bound.py "$S14" "$O/geometry38/adapt.npz" "$O/cross38.json" \
  --upper 0.15844663458080
```

### Physically normalized R38

Final one-body polishing again preserves the two-body representation:

- E1 **0.01856322072 Ha**; E2 **0.15844663458 Ha**, so **still rejected**.
- Raw Λ **338.60174291**, gap **5.23243857 Ha**, effective λ **59.29626656**; gap in domain.
- **10,928** angle T/pass, **29,469** total T, **115** peak angle qubits, **394** scored qubits; `J=5, L=6, K=2`.
- **491,520** independent dirty/padded XOR and undo checks; exact unchanged resource API agreement.
- Exact pre-rejection cost **688,476,261.67**, below the first-milestone cap by **3.145M**. This would be 4.8740× *if* E2 passed; it is not a score.
- Final archive SHA-256 `6b7408f00ac272c10ba426f817d4c9ed527ab3230da620cd0f02bade5df457f0`.

For R38, prepare the same `normalize-input.json` wrapper from the R38 adaptive receipt, normalize, and select the cheapest layout on the resulting word table via `paired_price.py`. Polish by alternating for 18 rounds, `--iterations 32 --max-cost-product 11648178 --stop-at-E1 .0195`. Finally run `paired_pages.py` on the polished archive with `--J 5 --L 6 --K 2` and the checks enabled.

On this **identical final R38 physical chart and the same J/L/K**, the earlier disjoint-page emission requires **12,090** angle T/pass (31,793 total T), versus **10,928** (29,469 total T) for paired pages at the same Q115 peak/Q394 scored. The unchanged resource API gives **742.771M** for the disjoint lookup, over the cap, versus **688.476M** for the paired lookup, under budget. Thus the paired layout supports three extra physical groups beyond R35 on actual chemistry words under the same first-milestone budget. Only the paired circuit was exhaustively replayed here; neither chart scores because E2 still fails.
