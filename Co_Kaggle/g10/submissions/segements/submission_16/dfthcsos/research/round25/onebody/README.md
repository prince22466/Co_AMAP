# Round 25: one-electron accuracy with seven-bit FeMoCo words

On the frozen two-body R24 chart, the budget-preserving design passes
the **0.020 Ha E1 limit**: **0.01629105435 Ha**, down 81.41% from
**0.08762403272 Ha**. The unchanged E2, **0.34650299967 Ha**, still
fails its independent 0.020 Ha limit. This is a partial physical gate,
not a new verified score.

| E1-passing candidate | Exact E1 Ha | Measured lambda | Exact forward T | Whole bill before E2 rejection | Ratio if E2 passed |
|---|---:|---:|---:|---:|---:|
| Budget-preserving (preferred) | **0.016291054** | 65.4330272 | 8,883 | **633.083841M** | **5.300403×** |
| Lowest E1 audited | 0.014654632 | 71.2490820 | 8,873 | 688.798719M | 4.871669× |

Both exact recompiled layouts use scored **Q391**, peak ANGLE **Q120**,
and pass all **245,760 dirty and padded forward XOR and undo
applications** each. The preferred candidate consumes only about 4.643M
extra budget compared to the R24 seed's 628.441M and is still **8.46%**
below the 691.621M rung cap. The exact word and resource calculations
cannot turn this into a score: the unmodified accuracy evaluation
rejects E2. See [preferred exact audit](tight-exact.json),
[lower-E1 exact audit](alternating-sixteen-exact.json), and [array and
circuit hashes](pin-manifest.json).

## Method and controls

For group j of the one-electron spectral reconstruction, let u_j be
the actual finite-word orbital and mu_j its matched physical eigenvalue.
At fixed native offsets and current matching, isolate the residual
with that term removed, H_j. The change in Frobenius error from replacing
only u_j is exactly determined by the signed Rayleigh form
`sign(mu_j) * (u_j.T @ H_j @ u_j)`, since the orbital is unit norm.

For a proposed word change d on one Givens edge, obtain the exact
new ray from the two-dimensional span after the remaining suffix,
`u(d) = u + (cos(d)-1)P + sin(d)D`. This cheaply scans all ±1/±2
integer moves; near local stalls it also tries paired integer moves in
the same ray. The optimizer checks the exact eigenvector assignment and
physical operator again after every sweep. Native shifts are introduced
only in the alternating arm, where each short L-BFGS restart directly
minimizes one-electron reconstruction error and admits only updates
that preserve the physical domain and the measured normalization cap
for the provisional lookup bill. Final pricing always recompiles the
actual words, including the 76 altered one-body rows. No changes were
made to organizer S or beta, the tree, two-body orbitals or two-body
coefficients.

| Arm | Matched five-step E1, Ha | Effective normalization |
|---|---:|---:|
| Unchanged R24 | 0.087624033 | 65.0899448 |
| Exact lattice only | 0.035170424 | 65.0899448 |
| Native offset only | 0.065966475 | 71.5585454 |
| Alternating | 0.022609115 | 69.6817160 |

The nearest frozen one-body frame starts too far from the allowed
affine set: even if all eigenvalues could be fitted independently
and the native offsets arbitrary, the frozen frame's E1 floor is
**0.061716635 Ha**. The projection deliberately retains all
thin-QR columns even if they are linearly dependent, so any numerical
extra directions only weaken that diagnostic. The fifth alternating
frame still has a relaxed floor **0.021373791 Ha**, explaining why
more native offset-only fitting would not suffice. Sixteen total
alternating rounds open the admissible span and satisfy E1. The
relaxed floor of the successful frame is **0.013230049 Ha**.

For a fixed-offset control, 22 single-ray passes reached
**0.023158359 Ha** while keeping the original native offset entirely
fixed. Ten subsequent cross-row pair passes reached **0.022753519**:
we compute exact cost of a paired move using both signed rank-one
changes and their Frobenius inner product. Pairing alone still did not
meet the gate. Starting there with a deliberately tighter provisional
lambda cap of 65.50, the next one alternating sweep reached
**0.019051208 Ha** at lambda 65.309385. After eight sweeps this
lower-cost branch reached **0.016291054 Ha** at lambda 65.433027
before final exact replay. The cap was purely a training choice, not
a change to verifier parameters; the final real resource product is
reported above. The arithmetic controls compare suffix formulas and
cross-row costs to explicit physical reconstruction on three small
exact oracles; all passed.

## Reproduce

Use the usual fixed molecular environment, plus this directory, the
Round 24 wide chart/emitter and the Round 18 spectral helper in the
Python path. Limit BLAS/OMP to one thread. Use the already-authorized
fixed FeMoCo FCIDUMP and unchanged official Python verifier. The seed
physical archive is the published R24 follow-up starting checkpoint
for this round, with SHA-256
`2818e9d594265cc896253beb915e19b6785c1fbbc11e756ef4f8b2ebfef10b0d`.

```sh
python -m unittest -v test_polish_e1.py
python polish_e1.py "$SEED" "$OUT/matched"
python polish_e1.py "$SEED" "$OUT/lattice" --arms lattice_only --rounds 22
python pair_rows.py "$OUT/lattice/lattice_only.npz" "$OUT/pairs" --steps 10
python polish_e1.py "$OUT/matched/alternating.npz" "$OUT/deep" \
    --arms alternating --rounds 11 --iterations 42
python price_and_audit.py "$OUT/deep/alternating.npz" "$OUT/exact"
python polish_e1.py "$OUT/pairs/pair.npz" "$OUT/tight" \
    --arms alternating --rounds 8 --iterations 32 --max-cost-product 10559000
python price_and_audit.py "$OUT/tight/alternating.npz" "$OUT/exact-tight"
```

For another medium chart, feed its unchanged two-body geometry and
the `effective_offset` / `one_body_words` archive from its corresponding
R24-style physical native-offset fit (or simply pass an existing
physically parameterized archive). Do not use offsets from a
different geometry. Set `--max-cost-product` to a conservative
whole-stack T×Q estimate for selection, then re-emit and audit:

```sh
python prepare_physical.py "$GEOMETRY" "$MATCHED_SHIFT" "$OUT/physical.npz"
python polish_e1.py "$OUT/physical.npz" "$OUT/polished" --arms alternating \
    --rounds 12 --iterations 42 --max-cost-product "$TQ"
python price_and_audit.py "$OUT/polished/alternating.npz" "$OUT/generic-exact"
```

[Five matched sweeps](matched-five.json) · [Frozen-shift tracing](lattice-twenty-two.json) ·
[Cross-row pairs](cross-row-pairs.json) · [Additional alternating continuation](alternating-sixteen.json) · [Preferred tight continuation](tight-alternating.json).
