# n86 signed-face stress preflight

Incumbent S13 n86 side 9.820535407…; material width 9.815535407. Owned geometry
only. A positive physical control is the same 86 labelled units padded only
enough for a strictly legal serialized witness. No fitted centers, no new
candidate and no score gain. This is not a claim about unrestricted n86.

## Models and results

All witnesses of impossibility are nonnegative weighted combinations of
necessary wall/SAT inequalities. No label's absolute position or contact
equality is preserved, and all labels outside the listed certificate are
unrestricted. The two upright decks and 21 tilted units are not fixed
obstacles. None of the following values is a best feasible width.

| Conditional model | Verified lower bound | Material gate |
|---|---:|---|
| Select old signed faces, fixed nominal bearings | 9.82053538765 | excluded |
| Physical SAT alone, 8 support tiles tilt independently ±1°, each participating relative center delta ≤.050 | 9.81595072852 | excluded |
| Physical SAT alone, same ±1.25° / .030 | 9.81626621259 | excluded |
| Physical SAT alone, same ±1.50° / .020 | 9.81621791483 | excluded |
| Physical SAT alone, same ±1.25° / .040 | 9.81547590370 | unresolved |
| Keep selected signed faces, 0.040 tangent slips, independent ±1° | 9.81737998852 | excluded |
| Keep selected signed faces, 0.040 tangent slips, three individually rotating cohorts ±2° | 9.81556646747 | excluded |
| Keep selected signed faces, 0.040 tangent slips, independent ±2° | 9.81181378913 | unresolved |

In the physical-SAT certificates there are 26 constrained pair interfaces,
6 wall supports in both coordinates, and 26 total labels. Only 8 are tilted;
the other 18 support labels keep their upright bearing. A relative center
delta is the Euclidean change in the difference of the two centers, only on
these 26 interfaces. This includes arbitrary common translation; it is not a
per-tile position box. For the selected-face variants, only tangential change
is restricted. Signed separator choice is an assumption there, not a
claim that those faces stay active or are forced by SAT; the normal direction
has no displacement restriction beyond the separator and walls. Coherent
angles permit three distinct shifts from the three nominal bearings; no
relative center equality or rigid grain is imposed.

## Certificate

Let `n,t` be the original signed SAT normal and tangent, `d` the new relative
centers, `b=t·d0` the old tangent offset, `δo` the owner's normal rotation, and
`ε=δother−δo`. The two-square face condition requires
`(n·d)cos(δo)+(t·d)sin(δo) ≥ f(ε)`, for
`f=.5(1+|cos(Δ0+ε)|+|sin(Δ0+ε)|)`. Every sign branch at the nominal angle
underestimates `f`; Taylor gives the affine lower envelope
`f0+f1 ε−√2 ε²/4`. For `|t·d−b|≤ρ`, rearrangement gives
`n·d+(b+f1)δo−f1δother ≥ f0−√2 ε_max²/4−ρ θ_owner−|b|θ_owner³/6`.
The denominator `cos(δo)` can be removed in this direction because the
resulting numerator is positive. Standard analogous wall supports use the
same Taylor error. Full details are independently replayed row by row.

To infer SAT faces, for each alternate axis a relative center tube of radius
`r` bounds its absolute projection by
`|n_alt·d0|+r+|t_alt·d0|sin(θ_owner)`. Its support is at least 1 and at least the
smooth Taylor lower envelope. A strict negative alternate slack leaves only
the reported survivor. Same nominal bearing with two independently rotated
owners is handled by a midpoint normal: writing half their angle difference
as `α`, the support reserve is exactly
`f(2α)−1 = (cos|α|−sin|α|)sin|α|`. Bound the midpoint tangential projection
above by `T=|b|+r+‖d0‖θ`. If `T<cos θ−sin θ`, either separating owner forces
at least `1+(cos θ−sin θ−T)sin|α|` on the midpoint normal. A chord lower bound
for sine yields both linear sign inequalities and allows each tile to pivot
independently. The weakest alternate guard of the ±1°/.050 certificate is
>0.0108966. This is not a numerical assumption of a unique active face.

For any archived weights `w≥0`, packings satisfy
`L(1+‖r_xy,L‖₁) ≥ wᵀh−θ‖r_angle‖₁`, where
`r=e_L−Aᵀw`, since all center entries are in `[0,L]` and tilt deltas in
`[−θ,θ]`. The tiny center residual is guarded, not assumed zero. The primary
LP only selects positive proof multipliers; it does not calculate packing
positions. `audit.py` independently reconstructs all nonzero rows from
the owned CSV and checks the physical SAT face predicates and dual inequality
using directed 47-digit intervals without running any LP. The actual
incumbent-scale control is accepted by pinned v20 via all four parsers.

## Reproduce from `Co_Kaggle/g9`

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_86_stress.stress autoresearch/temp8/dotty_1/ultra_86_stress
python -m autoresearch.temp8.dotty_1.ultra_86_stress.audit autoresearch/temp8/dotty_1/ultra_86_stress
```

Depends on existing owned `submission_13.csv`, official v20 notebook,
validation modules under `dotty_1/ultra_318` and `dotty_1/ultra_58_crossweave`,
and NumPy/SciPy/pandas/mpmath. Postprocess only a saved JSON/control with the
second line. Wider or different bearing inventories, more distant moves at
the selected contacts, or a different graph have not been excluded.

## Archived evidence

From the `Co_Kaggle/g9` directory, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xzf autoresearch/temp8/dotty_1/check_0613/n86-evidence.tar.gz -C autoresearch/temp8`. Archive SHA-256: `7657d9f8b9378b519926005b7defe1e2182c911ebe50d9ea592050b94ed19892`.
