# Exact center elimination over a continuous mixed-bearing branch

**No score offer.** This new method excludes n88 below the strict tested side **9.882441030481254** for a specified family, not the unrestricted problem. It finds a narrow continuous-coordinate, mixed-bearing calibration with no predetermined centers. S13 remains 9.882451030481254. No external coordinates, publishing, or Kaggle upload.

## Algebraic formulation and proof
For a branch with axis-aligned tiles plus bearings +θ and −θ, let t=tan(θ/2). On 0≤θ≤π/4, cosθ=(1−t²)/(1+t²), sinθ=2t/(1+t²). Hold a signed separating direction for each selected pair, with the choice anchored to a tile's longitudinal or transverse normal. Leave every center completely free, not in a local displacement window. Relative support for a pair of angle difference Δ is (1+|cosΔ|+|sinΔ|)/2 along any chosen tile normal. Multiply center/wall constraints by (1+t²)² to obtain rational polynomial rows A(t)x≤b(t), of degree at most four. Here x is centered on the outside square; each coordinate has |xᵢ|≤r=(L−1)/2 because every orientation's projection on either axis has width at least one.

For **any** nonnegative multipliers λ(t), analytic elimination of all center coordinates gives this necessary scalar condition:

    λ(t)ᵀ b(t) + r Σⱼ |(λ(t)ᵀ A(t))ⱼ| ≥ 0.

A numerical fixed-angle LP proposes stress multipliers; they are rounded to exact nonnegative rationals and not trusted until their polynomial bound is verified. For each interval, either use constant multipliers from its midpoint or interpolate the rational endpoint multipliers affinely (hence nonnegative throughout). The scalar supports are polynomials of degree up to 5. Bound each coefficient polynomial in Bernstein form over the entire interval; known signs are aggregated in a single polynomial, unknown-sign terms receive an exact rational interval upper bound. An interval is certified impossible only when the exact scalar upper bound is strictly negative. Solve and validate actual center coordinates only at surviving witness samples; a feasible LP or floating objective alone does not count.

The closed interval [0,.41421357] contains tan(π/8)=√2−1. For the tiny rational extension beyond 45°, the polynomial for the ±θ pair replaces |cos(2θ)| by cos(2θ), which only **weakens** that support requirement; proof over the enlarged interval is therefore sound and includes the exact 45° endpoint. Not an angular sample grid.

## Nontrivial positive control
Two disjoint rectangular rails have three +θ and three −θ tiles respectively, plus a separate axis-aligned tile. Their signed contacts and collinearity are exact; they translate freely inside known bays. A rail has extent 3cosθ+sinθ by 3sinθ+cosθ; bay 2.920×2.725 admits only an interior sliver of angle. All ten 5° grid angles miss. The adaptive solver starts from the entire arc without centers, rejects 31 intervals after 69 nodes, and finds a legal packing at **41.06908867°**. All three pinned routes agree on a side of **5.9374448857**. Independently the exact support inequalities confirm a whole guard-padded feasible interval t∈[.3743,.374301] and its explicit rational centers. The test calibrates finding an interior angle via coordinate elimination, not catching a planted t on a grid.

## Real n88 result
Use pinned S13 only to label 65 axis / 19 +θ / 4 −θ tiles and select one current signed separator per pair. Legacy positions are not retained, otherwise used as trust bounds, or imported from outside.

| Family | Adaptive nodes | Verified exact panels | Unresolved | Legal strict candidate |
|--|--:|--:|--:|--:|
| Original selected signed graph | 153 | 77 (43 constant, 34 affine) | 0 | none |
| Drop 81 near-tied independent-direction pair rows outright | 129 | 65 | 0 | none |

Both unions exactly cover [0,.41421357]. The original worst scalar upper remains negative (~−1.74e−7). The second case is a real relaxation: any angle or face choice for the 81 deleted pairs (even permitting them to overlap) would still need to satisfy the remaining rows. Their selection rule is ≤1e−6 incumbent separation slack, two signed projections within 1e−6 of the best and a normal difference greater than .025. The complete proof still does **not** preclude changing other signed normals, allowing the two rotated cohorts to choose independent angles, redistributing labels, or a smaller improvement than the tested 1e−5.

A loose historical-angle diagnostic with centers fully refitted passes all three pinned v20 routes at **9.882452010481254**. This confirms the branch describes a real mixed packing and the strict proof is not an inconsistent graph. It remains worse than S13. No score offer.

The independent audit rebuilds the exact multipliers and polynomials and uses de Casteljau interval restriction, not the generator's translated power-to-Bernstein expansion. It checks every negative certificate, no uncovered gaps in either real arc, and all three parser routes on the two calibration witnesses and two legal real diagnostics. A meaningful next route would release some non-tied main separators or give the +θ and −θ groups genuinely independent angle parameters; there is no reason to sample more shared angles in these two branches.

## Replay from `Co_Kaggle/g9`

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p algebra_run
D=autoresearch/temp8/dotty_1/ultra_algebra
for x in control n88 n88_relaxed; do gzip -dc "$D/$x.json.gz" > "algebra_run/$x.json"; done
python -m autoresearch.temp8.dotty_1.ultra_algebra.audit algebra_run --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_algebra.audit_independent submissions/submission_13.csv algebra_run/n88.json
python -m autoresearch.temp8.dotty_1.ultra_algebra.audit_independent submissions/submission_13.csv algebra_run/n88_relaxed.json
```

To regenerate instead of replaying certificates, run `eliminate algebra_run/control.json`, `realscan algebra_run/n88.json --n 88 --nodes 620 --baseline submissions/submission_13.csv`, and `realscan algebra_run/n88_relaxed.json --n 88 --nodes 360 --relax-ties --baseline submissions/submission_13.csv` under the same module prefix. The checked-in gzip files retain the exact multipliers; audits do not need to resolve the LPs. Dotty_1 independently recomputed all 142 real interval bounds with a homogeneous binomial expansion and checked full arc coverage and the saved CSV diagnostics.
