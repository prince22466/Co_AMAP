# Round 3: parallel shape / precision / circuit work

**30× remains unmet.** Keep Submission 14 at 1×:
3,355,599,588.32 local DFTHC-SOS cost, requiring **111,853,319.61 or
lower** for 30×. No Kaggle submission, new reference data, or edits to
the official verifier.

## Work split and handoff contract

| Lane | Can run independently on | Hands off |
|---|---|---|
| Resource budget | Reference + frozen shape/bit plan | A budget for ANGLE Toffolis; hard bounds separate from compiler estimates |
| Compact geometry | The official FeMoCo integrals | Quantized atom/weight fit, exact E1/E2, gap and normalization; failures labeled diagnostic |
| Precision and lookup co-design | A known original passing seed | New word archive, exact molecular constraints, and output dependency evidence |
| Circuit compilation | A stable word table or a labeled test fixture | Exact ANGLE files, configuration, Q/T, and arbitrary-target/padding checks |
| Independent verification | A frozen candidate and provenance | Default full replay receipt or failure; sole authority on a local PASS |
| Integration | All small receipts, no borrowed entrants | Pair changes, rerun meaningful candidates, and publish one clear record |

The handoff is one immutable factorization archive, shape R/B/C, brot,
batch J, numeric gates, source recipe, and then one contiguous compiled
ANGLE family. The [intake wrapper](verification/README.md) seals bytes and
checks the originally supplied verifier/data before replay. Geometry and
compiler work can proceed in parallel; an ineligible chemistry diagnostic
never becomes an accepted circuit score. Only retest full verification for
a passing candidate with a meaningful potential gain. The round also
reran Submission 14 independently: the entire official parsed receipt
matched, including all **254,464 shots** and the submission digest.

## Results and decisions

| Arm | Cost | Ratio vs S14 | Evidence |
|---|---:|---:|---|
| Round 2 best | 2,011,393,939.34 | 1.668296× | fixed comparison |
| C25, same original 11-bit word family | 1,994,683,775.13 | 1.682271× | [full replay](receipts/c25-official.json) |
| C24, same original 11-bit word family | 1,987,601,936.73 | 1.688265× | [full replay](receipts/c24-official.json) |
| C25 + 20 compiler-aware low-bit planes | **1,959,412,708.14** | **1.712554×** | [full replay](receipts/sep20-official.json) |

All three new local passes used 254,464 shots, 664 score qubits,
and ≤120 qubits in every ANGLE circuit. C25 is safer from the E2 cutoff
(0.410279 mHa margin versus C24's 0.038822 mHa) on the measured stack.
The joint C25 arm improved the prior local best by **2.5843%**.
Its 20 selected low-bit output planes removed **640** mixed Toffolis per
lookup pass, or **1,280** over the two passes, and it passed with
19.735263 mHa E2. The independent compiler check exercised every address
including padding with four arbitrary nonzero target patterns per address,
in both directions with phase and workspace checks. None matches the
30× target. Performance here is verifier cost, not
wall-clock or a public leaderboard result.

**[Tensor geometry: what it tells us and what it does not](TENSOR_GEOMETRY.md).**
An unrestricted rank-320 PSD fit could meet the two-body error budget;
the tested compact orbital groups could not. Weight-only repair and four
simple post-hoc groupings are not good uses of another swarm. The next
large-gain experiment should move the atoms and their group assignments
before polishing coefficients, at a resource-budgeted precision, then
penalize measured expensive cross-terms rather than word entropy alone.

- The original R16/B20/C20 direct eight-bit pursuit got from 12.18418
  Ha (zero fit) to 2.90384 Ha. Continuous refinement and coordinated
  geometry→lattice handoff reduced it further, still far above .020.
  [Fit and repro](fit/COMPACT_FIT.md).
- Current winning high-R geometries cannot reach 30× merely by changing
  the ANGLE compiler or precision; the zero-lookup optimistic
  all-precision floor remains above target. See
  [shape and measured lookup budgets](budget/resource_budget.jsonl). Even with zero ANGLE Toffolis and the strict molecular
  normalization floor, the all-precision lower floors for these geometries
  are 156.51M (C25) and 151.62M (C24), above 111.85M. Cheap A≤256
  lookup proxies that beat the budget have at most 180 available
  factor rank and are excluded by FeMoCo's rank floor of 290.
  A replay must meet both constraints, not just one.
- The supervised 10-bit recoding routes test a useful repair mechanism
  but do not change these hard shape budgets. The best exact word-level
  10-bit continuation reached **20.0483 mHa**, still a rejection.
  Track numeric rejections
  and exact full passes separately.

## Reproduce the channel result

From the repository root use the original verifier and hash-checked
FCIDUMP as in the main README. Point P16 to Submission 16's dfthcsos
directory, R3 to its research/round3, and TMP to a fresh directory.
The S14 input is its original factorization archive. Allow deterministic
floating-point tolerance; different BLAS can change artifact bytes.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
# Either rebuild the Round 1 original C28/11-bit seed from the main
# README (build_submission --compiler banked-basis) or stage the same
# numerical pipeline through its final exact sign gauge. Set SEED to the
# submission.npz from that C28 build. The Round 2 R64 binary is not needed.
python "$R3/coord_channels.py" "$SEED" --bits 11 --out "$TMP/coord" \
    --channels 27 25 22 20 --sweeps 5
g++ -O3 -std=c++20 "$P16/rotate_offsets.cpp" -o "$TMP/rotate"
python "$P16/rotate_offsets.py" "$TMP/coord/numerical_pass-c25.npz" \
    "$TMP/c25.npz" --executable "$TMP/rotate" --sweeps 12
python "$P16/banked_anf.py" "$TMP/c25.npz" "$TMP/c25-circuits" \
    --brot 11 --batch-size 3 --low-width 6 --bank-bits 2 --compress-output
python -m dfthcsos.verify "$TMP/c25-circuits"
```

For C24, before the exact offset rotation, continue from the **ungauged**
C25 word-pass archive:

```bash
python "$R3/coord_channels.py" "$TMP/coord/numerical_pass-c25.npz" --bits 11 \
    --out "$TMP/deep" --channels 24 23 --sweeps 15
python "$R3/coord_channels.py" "$TMP/deep/diagnostic_reject-c24.npz" --bits 11 \
    --out "$TMP/deep24" --channels 24 --sweeps 72
```

Then use the same rotate, compile, and full verify commands with the C24
word-pass archive. Treat a generated chemistry rejection as a stop, not
as permission to alter the gate. The experiment also logs C23, C22, C20,
and the exact error trajectories in receipts.

## Reproduce the joint best after C25

Apply the 11-bit lattice modification to the **gauged** C25 archive from
the first recipe, then run the same exact compiler and official verifier.
The 20 selected bit planes, original archive hashes and exact gates are
in [the word receipt](receipts/sep20-word.json). The choice of low 6 physical
address bits and the batch width J=3 must match the compiler.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$P16/research:$P16:$VERIFIER_PARENT${PYTHONPATH:+:$PYTHONPATH}"
python "$R3/precision/separable_batches.py" "$TMP/c25.npz" "$TMP/c25-parity" \
  --bits 11 --batch 3 --attempts 36 --max-pairs 20 --polish 8
python "$P16/banked_anf.py" "$TMP/c25-parity/parity-20-PASS.npz" "$TMP/c25-joint" \
  --brot 11 --batch-size 3 --low-width 6 --bank-bits 2 --compress-output
python -m dfthcsos.verify "$TMP/c25-joint"
```

Here VERIFIER_PARENT is the competition package directory that contains
the official dfthcsos module, and the published FCIDUMP must be hydrated
there. The reproduction is a search that can change with floating-point
tie-breaks: only promote the locally generated files if the word checks
and full replay both pass. [Precision method and reproducible flags](precision/QUANTIZATION_R3.md).
