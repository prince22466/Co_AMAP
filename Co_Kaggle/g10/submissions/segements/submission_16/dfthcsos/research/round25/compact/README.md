# R25 compact 30× lane: exact zero-Toffoli orbital reparameterization

The original R23 diagnostic is fixed to SHA
`15358f8664caf71c13f1851b7b8aa008573ec9a80ba66a1ea742399f0fc35f8f`,
R20/B31/C15 with b6 integer angles on the original FeMoCo data. Its
word-only E2 enters at **1.494479928 Ha**, with 1,226 forward Toffolis
and peak ANGLE Q128. The 30× conditional resource limit at λ=52 for
this layout is 1,251 T/pass. λ=52 is only a comparison scenario and
was not measured on these rejected fits.

## Shared output functions change actual orbital rows without paying T

For lookup delta table (Y_j), let (m=Y_ja) be a binary column
combination that vanishes on the 76 fixed one-body inputs. Padded
addresses are already zero so (m) also vanishes there. Add (m) to
the selected output bits (v), using (a^Tv=0). The rank-one binary
linear map (I+av^T) is invertible. Surrounding each existing exact
dirty XOR lookup by the inverse and the forward CNOT sequence
implements (zmapsto z+Y_j(I+av^T)) while leaving the input, work
registers, Toffoli count and width unchanged. This **changes the
decoded two-body table** rather than just representing the same table
in a different output basis. It adds CNOT gates, which are not scored
as Toffolis in this benchmark; no runtime claim follows.

With the same waveform available in two adjacent delta spans, adding
it twice at the same output positions cancels from the XOR prefix after
the second delta. Only the desired 8-angle word batch changes; all
other angles, one-body inputs, and padding stay fixed. In this fixed
archive, one-body output ranks are 8–10 whereas the entire corresponding
delta output ranks are 15–47. The admissible paired intersections have
dimension at most 8 in the measured single-bit scan. They offer
coupled across-group geometry movement but not arbitrary row access.

Use the same seven cyclic PSD sweeps in the geometric and frozen arms.
For each visit, use either one target bit (paired or suffix control)
or a whole mask of target word bits sharing the waveform (multi).
Prefer sparse supports, and for the multi-bit arm use new molecular
directions from the largest signed residual eigenmodes along with
local gradient proposals. Accept only after recomputing the full
molecular objective with refitted group coefficients.

| Variant | Exact FeMoCo E2 | Changed physical rows / groups | Isolated emitted lookup |
|---|---:|---:|---:|
| Frozen equal-sweep refit | 1.486133206 Ha | 0 / 0 | Existing R23 circuit |
| Single bit, paired deltas | 1.484274396 Ha | 8 / 4 | 1,226 T/pass, peak Q128 |
| Single bit, propagated suffix | 1.484684114 Ha | 11 / 6 | Algebraic control; not emitted |
| Multiword, paired deltas | **1.483440251 Ha** | **11 / 6** | **1,226 T/pass, peak Q128** |

Both emitted families passed all **81,920** dirty/padded/XOR/undo
applications. The best exact result is **0.18%** below the matched
frozen control, with scenario budget product 110.828328M. Its global
fixed-span screen gives **1.065050 Ha** with explicit containment and
orthogonality checks; its exact symbolic support floor is **1.042214 Ha**.
The PSD leakage-corrected group witness is weaker here (0.844684 Ha). It still fails the **0.020 Ha** accuracy
gate by a wide margin. No complete accepted score, verifier change,
or material 30× chemistry breakthrough.

See [multiword fit](multi-fit.json), [paired and suffix fit](shears-fit.json),
[multiword emitter receipt](multi-exact.json), [paired emitter receipt](paired-exact.json),
[multiword fixed-span certificate](multi-witness.json).

## Stronger controls: the cost/geometry tradeoff remains

- Cartesian high-address × low-address bit changes are rank at most
  one in the L6 mixed coefficient layout (at most two with L5). None
  of the screened rectangle or scatter changes improved after exact
  projected refits; both end at the equal seven-sweep frozen loss.
- Unrestricted nonlinear geometry at the **same shape** reaches
  **0.893714 Ha** before b6 encoding. Rounded and refit E2 is
  **1.253315 Ha vs 1.491836 Ha** frozen (16.0% lower). However, its
  tested J7 stock resource count is **3,053 T/pass, peak Q122** and
  gives **180.336M** at λ=52, still **162.254M** even at the optimistic
  normalization floor. This is a static compiler result, not a bound
  on all circuits and not a full verification.
- Reprojecting this denser teacher into the existing invertible
  paired-delta output spans cannot recover the improvement. The best
  resulting frozen-circuit geometry is **1.490832 Ha vs 1.490220 Ha**
  frozen at three refits. Coordinating up to 167 field changes through
  global invertible maps still makes the fit worse. Exact zero-T
  conjugation is feasible, but the incumbent function spans do not
  express enough useful motion under the tested projection.

All three negative branches and matched counterfactuals are in
[negative-controls.json](negative-controls.json).

## Reproduce

Use the original hydrated FeMoCo FCIDUMP, S14 archive, and exact R23
winner archive and freshly emitted mixed circuit family. See
[R23 mixed layout](../../round23/winner/README.md) for reconstruction
of the base. Add the R25 directory, the R24 multigroup fit helpers,
R22/R23 mixed compiler helpers, R21 symbolic support helper, R16
native helper and usual FeMoCo dependencies. Use one BLAS/OMP/Rayon
thread. In a separate output directory:

```sh
python test_rectangles.py
python test_shears.py
python rectangles.py "$S14" "$R23" "$OUT/rectangles" --steps 10
python refit_rectangles.py "$S14" "$R23" "$OUT/projected" --steps 7 --screen 12
python function_shears.py "$S14" "$R23" "$OUT/shears" --steps 7 --screen 12 --short 6
python multi_shear.py "$S14" "$R23" "$OUT/multi" --steps 7 --screen 24
python emit_shears.py "$R23" "$R23_MIX" "$OUT/shears/paired.npz" \
    "$OUT/shears/receipt.json" paired "$OUT/paired-exact"
python emit_shears.py "$R23" "$R23_MIX" "$OUT/multi/multi.npz" \
    "$OUT/multi/receipt.json" multi "$OUT/multi-exact"
python union_retract.py "$S14" "$R23" "$OUT/dense-teacher" --steps 18 --sweeps 3
python compile_projection.py "$S14" "$R23" "$OUT/dense-teacher/nonlinear.npz" "$OUT/reprojected"
```

The two test scripts check exact combined quadratic/Gram cost changes,
finite Boolean tensor rank for the rectangle, guarded common
waveform calculation, and the order of interacting exact dirty CNOT
conjugations against an independent synthetic decoder.
