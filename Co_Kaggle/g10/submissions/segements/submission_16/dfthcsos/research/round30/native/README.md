# Round 30: reuse the verified native groups at a smaller address budget

This negative experiment holds the original FeMoCo packed two-body target
and organizer symmetry shifts fixed. It starts with the verified Round 19
b10 R65/B60/C28 native orbitals (SHA-256
`8669488ef36f7fcc330e31409faec68005f97cade11333b02ad83d8ae5274415`,
decoded E2 **0.019995030 Ha**). Each chemistry gate is **0.020 Ha**.
The candidate shapes are narrower and have more groups than the adaptive
R33/B69/C24 lane. Both tested shapes use the original tree and actual
seven-bit words decoded after round-to-nearest/even word conversion. No
modified verifiers, new Hamiltonian, or score claims.

## Controls and globally complementary allocation

For each retained teacher group, take the largest C physical coefficient
channels, with extra weight on larger channels. The magnitude control keeps
rows with the largest projected coefficient norms; the conditional arm
recursively deletes the row that gives the exact smallest increase in weighted
teacher projection error. Schur updates account for the surviving rows'
ability to reconstruct the discarded ray. The seeded random control keeps
the same number of original rows per group.

The two complementary R60 arms start from the same 25 conditional rows per
group. Each fill ranks legal rays by the decrease **`||Hq||_F²`** in the
one-sided residual **`||H(I-P)||_F²`**, where **`q`** is a candidate's
normalized component orthogonal to the current global physical span **`P`**.
The ownership-only control fills from the original group. The redistribution
arm may borrow a ray from a saturated/retired group into an eligible group
selected by normalized teacher-channel affinity (at most five transfers
per receiver). The best redistributed arm uses **192** transfers; **55**
come from the five retired groups. Neither method changes individual angle
words beyond the identical initial b10→b7 conversion. All selections are
distinct and meet the same width and group-channel budget.

The decisive diagnostic is the *two-sided* physical span floor
**`||H−PHP||_F`**. Every fitted candidate with these fixed physical rows,
even if grouping/rank/PSD constraints are removed, lies in the span, so
the floor is necessary for these specific supports. Q comes from pivoted
QR; full selected row rank and physical reconstruction errors below
`4e−15` were confirmed. The floor is not a bound for untested b7 geometry.

| Shape and selection | Exact span floor (Ha) | Exact decoded capped teacher initializer E2 (Ha) |
|---|---:|---:|
| R65/B35/C14, random | 0.654747706 | 4.794596385 |
| R65/B35/C14, magnitude | 0.172575508 | 2.231181446 |
| R65/B35/C14, conditional | 0.189707638 | 2.125968157 |
| R60/B38/C16, magnitude | 0.158597597 | 1.892490597 |
| R60/B38/C16, conditional | 0.166011659 | 1.820962083 |
| R60/B38/C16, own-group complement | 0.110356393 | 2.302969057 |
| R60/B38/C16, redistributed complement | **0.097740629** | 2.532050963 |

The redistributed floor is **38.37% below** the magnitude control and
**11.43% below** its matched same-core ownership control. Improving global
support is not the same as improving the grouped fit. The only arm below
the permissive 0.100 Ha screen was the redistributed one. Three capped
PSD spectral sweeps reduced its exact E2 to **1.624429285 Ha**, still well
above the gate. The other arms did not consume additional coefficient
refits because their union floors already exceeded the screen. On the
conditional-selected *same rows* at their original b10 precision, the
floors were 0.138886298 and 0.120249774 Ha respectively: lost physical
support is an obstruction independent of b7 rounding in both subsets.

The surviving *screening* table's actual-word static compile plan is
**11,391** T/pass (J=5), ANGLE peak **122**, and scored Q **393**;
total T×Q **11,354,949**. This implies a scenario cost of **635.877M**
at held λeff=56, and maximum λeff **60.90919** to remain below the round's
**691.621M** cost cap. No fitted physical E1 normalization or emitted lookup
was attempted on this chemistry failure. No official or conditional
competition result was obtained for either shape.

## Whole-cohort retirement control

R38/B60/C21 holds exactly the same 2,280 b7 two-body addresses as R60/B38,
but preserves all 60 rows in each retained cohort and retires 27 whole
cohorts. Comparing highest native local Gram strength with diminishing-
return coverage of a deterministic 192-direction target sketch gave
exact union floors **0.100266893 Ha** and **0.103367095 Ha**, respectively.
Coverage improves its own surrogate (98.58% vs 98.19%) but worsens the
exact witness. Both floors independently rule out a pass with those rows.
Thus within-cohort row deletion alone is not the reason this attempt
fails: preserved full cohorts at the same address budget also miss. This
does not rule out a different whole-cohort selection or newly trained
directions. No refit or pricing was needed for this negative control.

## Reproduce

Use the original `$S14` and the above R19 b10 input `$R19`. In addition to
the established FeMoCo environment, set `PYTHONPATH` to the directories
containing `quantized_pursuit`, `channel_frontier`, and `oriented_pages` with
its existing compiler dependencies. Use separate new output directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
python test_narrow_native.py
python narrow_native.py "$S14" "$R19" "$OUT/r65" \
  --shape 65 35 14 --precision-control --price
python narrow_native.py "$S14" "$R19" "$OUT/r60" \
  --shape 60 38 16 --precision-control --price \
  --arms conditional magnitude complement redistributed
python native_group_control.py "$S14" "$R19" "$OUT/native-group-control.json"
```

[Sixty-five-group receipt](r65-b35-c14.json) · [Sixty-group receipt](r60-b38-c16.json) · [Whole-cohort control](native-group-control.json)
