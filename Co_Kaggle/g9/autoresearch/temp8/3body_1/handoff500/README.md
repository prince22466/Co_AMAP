# Removing the five strongest candidate contacts still pins n500

**Stopped before changing any tile's aspect.** This fixed-bearing handoff needed a true width at most **22.842134851048567**, .001 narrower than S13. Even granting all five selected pairs *permission to overlap* and letting all 500 centers rearrange cannot get there while preserving the other specified projection inequalities. The same was true for the five weaker controls. The solver performed one locked fit and 12 optimistic releases in 4.16 CPU seconds. **No restoration solve, no rectangle deformation and no competition gain.**

## What was measured

The original 500 rows scored **22.8431348510485673415…** on the worst of the three pinned transports. The minimum double-precision gap was about 1.03e−14, so the branch was initialized using the registered center guard ×(1+1e−9): **22.843134872891702**. The all-locked fit with a separate 2e−8 contact/wall guard produced **22.843135282804748**. All three groups passed decimal, round-trip and default v20; an independent corner-projection calculation covered all 124,750 pairs in the locked output.

The earlier [selection metadata](../../research_astra_solver/coupled/selection.json) recorded 17 positively loaded contacts among 29 mixed-contact candidates. Its actual maneuver experiment ran at 338, not 500. We preselected those ranked 1–5 and a same-class comparison ranked 6–10, not a random sample. An edge's positive dual in one basis is a sensitivity, not a promise of release. The new hard endpoint must preserve every other registered near-pair separation, plus its new directions on the switched pairs. Omitting the latter entirely and requiring no solver safety padding is thus optimistic.

| Release | Center LP side (approx.) | Checked lower bound, rounded down |
|---|---:|---:|
| All five higher-load pairs together | 22.84313485104824 | 22.843134850797 |
| All five comparison pairs together | 22.84313485103843 | 22.843134851034 |
| Weakest lower bound over these and ten individual releases | | 22.843134845297 |

**Alternate support remains.** The higher-load release certificate uses 342 other pair rows, including four control pairs. The control release certificate uses 213 other pair rows, including one higher-load pair. Their intersection is 119 pair rows, not necessarily a sufficient support by itself. Each certificate has no nonzero coefficient on its own released set. This establishes alternative pinning to within 6e−9 here, **not literal equality to S13**. It does not exclude changing all ten pairs together, different retained directions, other tile bearings at return, or different packings.

## How to verify

[Static auditor](audit.py), [checked fractions and row indices](out/audit.json), [source and ranked IDs](out/source.json), [LP record](out/result.json), [frozen method](PLAN.md). The ten singletons are indices 0–4 in each arm, the joint releases index 5. All side comparisons use actual unrounded values, not the rounded table.

Each retained signed plane u contributes u·(c_i−c_j) ≥ h_i(u)+h_j(u), using both physical unit-square supports. Each wall contributes W/2 ± c_ij ≥ h_i. Multiply by nonnegative integers obtained by rescaling the saved LP weights; no floating output of the optimizer is accepted as proof. Summing gives

    (T/2) W + Σ r_i·c_i ≥ B,

where T is the sum of wall weights. Any relevant challenger in a centered box of side ≤24 has every component of c_i in [−12,12]. Thus W ≥ 2(B−12Σ||r_i||₁)/T, **even without the LP's .125 trust radius**. The verifier uses the exact stored binary64 directions as rationals. For both original and guarded decimal bearings it evaluates sine and cosine by exact integer Taylor numerators through degree 24; |θ|≤2 gives error ≤2²⁵/25! before rounding. After rounding to units of 10⁻¹⁴, total error per component is <10⁻¹⁴, charged against each support. This tests each frozen certificate against the original and the guarded angles separately. Only the stated directions must remain: the 1,812 near-pair set and its omitted rows define the model, not an unrestricted non-overlap theorem.

Had an endpoint qualified, the apex would have needed both old and new separating directions. Along each half, interpolate centers, width and log lengths. Every required projected support is a nonnegative sum of exponentials of affine variables, hence convex. Endpoint checks therefore imply separation throughout each half with its own fixed directions, including all retained pairs and walls; distant pairs stay disjoint by the circumradius bound in the plan. This **conditional argument** is not evidence that a non-square path was run.

Static replay only, from this folder with the adjacent verification modules:

    sha256sum -c checksums.txt
    ./run.sh unused out audit
