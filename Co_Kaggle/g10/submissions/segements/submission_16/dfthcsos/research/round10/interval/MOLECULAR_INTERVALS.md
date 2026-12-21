# Round 10: chemistry-ranked coherent intervals

Fixed FeMoCo R27/B23/C16, five-bit chart, original S14 target and
unchanged word evaluator. The starting table is the actual Round 9
low-three-bit K0 fitted archive **after** high-address label adaptation.
This is a numerical diagnostic, not a submission or a whole-score
claim; the one-body rows are untouched.

This experiment adds low-address variability (exceptions), not new
high-only window labels. For each of the three low bit planes, window of
64 addresses, and same angle lane in up to three consecutive J7 batches,
test one common XOR correction mask. At each address include the bit
when a strict majority of the affected words has a first-order downhill
sign for that flip. Both rankings regenerate this same proposal rule
at the start of each of two sweeps. The Hamming-count arm ranks by
the reduction in number of mismatches to those binary descent votes.
The chemistry arm ranks by the signed change in the linearization of
squared molecular E2. The actual residual, including all affected group
Gram cross-terms, decides whether any screened proposal is accepted in
**both** arms. No coefficients change while selecting exceptions; at the
end both arms and a no-word-change control receive two identical guarded
blockwise PSD coefficient refit sweeps. Ranking is the only difference
between exception arms. This small adaptive search is not an optimum.

## Cost and correctness

When the same XOR correction is applied to source tables in a contiguous
interval [a,e), it occurs twice and cancels in each interior difference
D[k] = X[k] XOR X[k−1]. Only D[a] and, if live, D[e] can change. Each affected plane's raw mixed GF(2)
rank changes by at most one. Paired-rank DFS Toffoli increment is computed
exactly on each endpoint; sum with cache overhead is a safe upper bound
after exact output compression. Never accept above 1,348 forward T,
the budget at the hypothetical normalization λ=52 for this particular
shape, bit width, and ANGLE compiler. No one-body or zero padding row is
changed; high physical-sign gauge is unchanged. End-to-end frozen-input
rank checks, independently reconstructed molecular residual, unchanged
E2 word evaluator, and exact emitted Toffoli count/width checks all run.
The chemistry arm additionally simulates all 1,024 lookup addresses with four dirty target values per address,
including padding, and checks both forward and undo as in Round 9.

## Reproduction

Follow Round 9 `template/EARLY_XOR_TEMPLATES.md` to recreate the
`adapted-low3.npz` input; its SHA-256 is recorded in each receipt.
Use the same pristine S14 archive, pinned organizer molecular input,
fixed shifts and verifier dependencies; define `P` as Submission 16
DFTHC-SOS directory and `V` as the verifier package parent. Outputs use a
fresh directory `OUT` and contain scratch archives, not submission data.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R="$P/research"
HERE="$R/round10/interval"
export PYTHONPATH="$R/round9/lookup:$R/round8/budget:$R/round7/architecture:$R/round5/budget:$R/round4/budget:$R/round4/precision:$R/round3/budget:$R/round3/fit:$R:$P:$V"
for mode in refit-only hamming chemistry; do
  flags=()
  [[ "$mode" == chemistry ]] && flags+=(--check)
  python "$HERE/molecular_intervals.py" "$S14" "$ADAPTED" "$OUT/$mode" \
      --mode "$mode" --trials 48 --rounds 2 "${flags[@]}"
done
```

## Matched main result

| Ranking | Exact trials | Accepted | Before shared PSD refits (Ha) | Final official word E2 (Ha) | Emitted T/pass / peak Q |
|---|---:|---:|---:|---:|---:|
| Unchanged words | 0 | 0 | 6.117421 | 5.967757 | 1,245 / 115 |
| Vote Hamming count | 96 | 45 | 6.005460 | 5.797679 | 1,315 / 115 |
| Signed molecular derivative | 96 | 17 | 5.964172 | **5.617077** | **1,267 / 115** |

Molecular ranking reduced error 3.12% versus Hamming ranking and 5.88%
versus matched refits alone. It uses 48 fewer forward Toffolis than
Hamming ranking, but 22 more than refits alone. The chemistry arm
passes 90,112 simulated dirty-word/padding/undo applications. Its
resource scenario at λ=52 is 108.731M versus a 111.853M cap; actual
molecular E2 is still 281× the 0.020 Ha gate. No full chemistry, shot
replay, actual λ normalization or competitive score is claimed.
Detailed receipts are in [receipts](receipts/).

For independent reproduction of the post-fit frozen dictionary check, add
`$R/round9/template` to the environment, then run its
`dictionary_floors.py "$S14" "$OUT/floors.json" "$OUT/hamming/diagnostic.npz" "$OUT/chemistry/diagnostic.npz"`.
That test ignores all grouped-block and PSD coefficient restrictions,
optimizing over the full span of the fixed measured rank-one orbital
features. It is a property of the specified dictionary, not all
fixed-FeMoCo fits or all assignments of the lookup budget.

The optional `--compressed` screen charges exact mixed rank *after*
output compression on each changed endpoint, not the conservative
independent-plane sum. To compare rankings at a literal 1,280 emitted
T/pass envelope, rerun the two ranked arms with `--compressed --cap 1280`.
Use `--max-run 1` for the chemistry-only isolated-window control, and
`--rounds 4` for extended trials. The one-body words are deliberately
pinned for all comparisons, including after coefficient refits.

The two ranked main-arm dictionary floors are **2.768245 Ha** (Hamming)
and **2.654659 Ha** (molecular), both lower than the R9 adapted start's
**2.885061 Ha** but still nowhere near 0.020 Ha. This confirms the
accepted word changes improve the orbital dictionary, not just the
final groupwise coefficient allocation.

With the same 96 molecularly ranked proposals and post-fit budget,
isolated, single-window masks (no multi-batch coherence) achieved
**5.494661 Ha at 1,268 T/pass**, beating the length≤3 arm
(5.617077 Ha, 1,267 T/pass). The main comparison establishes an advantage
for chemistry ranking; it does not establish an advantage for shared
multi-batch intervals. The proposal pool mixes run lengths when length
three is enabled; this does not rule out other joint interval algorithms.

At a tighter exact-compressed cap of **1,280 T/pass**, Hamming fully
used the gate budget and had **5.823977 Ha** after refits, while molecular
ranking repeated its **5.617077 Ha / 1,267 T/pass** trajectory unchanged.
The conservative independent-plane starting bound is 1,282 (above this
tighter cap) even though the circuit emits 1,245. This is why the tighter
comparison must charge compressed endpoint ranks directly instead of
the original bound.

With four rounds (192 exact trials plus the same two PSD refits), the
isolated lead persists: **5.387300 Ha / 1,275 T**, versus coherent-pool
**5.519386 Ha / 1,272 T**. Both updated lookups passed the full 90,112
simulated dirty-word/padding applications in their own logs. The
isolated arm's 109.037M resource scenario at λ=52 is still under the
111.853M cap; actual E2 remains about **269×** the 0.020 Ha gate. The
longer run is a continuation of this controlled screen, not an
independent trajectory or a verified submission score.
