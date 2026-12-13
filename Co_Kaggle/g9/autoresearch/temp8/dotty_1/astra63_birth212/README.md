# n211 → 212: two interacting rank returns

**Stop: no 212.** The closest open hole in the unaltered and reset hosts accepts a square of side 0.681156, not 0.685. Engaging either new upright terminal loses a full square in the constructive test. Engaging both yields 209 in both arms. With both terminals and the two intervening teeth that our search independently restored, 209 also saturates the split continuous upper bound below. Nothing here rules out other n212 packings.

Run `python -B -m autoresearch.temp8.dotty_1.astra63_birth212.run` from Co_Kaggle/g9. No random choices, one local worker; 3.45 CPU s and 117248 KiB peak RSS on the reference run. Receipt SHA-256 `dd4e28e9aa0f9806572ccc237cece1b5b96f9f58d0ba7a0fdcb756f947cf5484`. Source of geometry: only the pinned S13 n211 rows in original zero-based order. Target 14.999, nominal workspace [0,14.998993]². The 14.980 follow-up was not triggered.

### Picking a rank

Place the owned n211 by subtracting lower vertex bounds then adding half the width slack, modulo π/2 for bearings. Sample empty regions with .025 pitch and 32 phases, screening by inscribed disks. For the best five spaced samples re-evaluate all 211 obstacles and all four walls; shrink the search scale by a factor three around the largest gauge seven times. The sampler is not an upper bound. The best confirmed square, (2.655693,14.658409), bearing zero, sits just above the two interleaved ranks. A second interior sample on the same pair of ranks is near (1.25,4.4). The opposite corner's .65505 is not on this transfer path. A separate integer cover rejects side .685 anywhere in [0,15]² for the fixed nominal hosts, **both** before and after the reset.

Move #7–10 vertically to y₁₃₈−2+[0,1,2,3], a nonuniform descent of .001813, .005777, .151165, .155827; verify 211 before changing any tilt seats. The shared 193-seat substrate excludes two chains:

- L: 11,12,136,174,178,104,106,108,187
- R: 140,141,172,175,163,105,107,185,162

S is an upright at (x₄+1,y₁₀+1) after the descent, T at (x₁₀₃−1,y₁₀₃). S interferes with #11/#140 by .55438/.09273; T with #162/#187 by .38307/.00744, in SAT separation. We must replace 19 full squares for a gain. When S or T is not active, retain original #140 or #187 respectively as start/stop. The single-rank comparison also holds all seven nonterminal R members exactly. Each search can insert up to the same 19 positions including these payments. No side is credited separately.

| Starts/stops | Single-rank total | Two-rank total |
| --- | ---: | ---: |
| 00 original / original | 211 | 211 |
| 10 S / original | 210 | 210 |
| 01 original / T | 210 | 210 |
| 11 S / T | 209 | 209 |

At 11 the dual sequence genuinely links the two lines. S replaces #11/#140; a fresh upright (1.662803,5.502722) interferes with #11/#12; then the re-registered tilted (2.423510,6.804105) interferes with #12/#172. That connected component spends four labels for three seats. Returning the remaining interior doesn't cure that deficit, and T spends two more for one. The two middle teeth #104/#105 return within 1.7e−14 of nominal, not by requirement in the dual run. The single-rank 11 instead holds #172. Both reach the same legal total.

### Event search

All arms use the same 96 horizontal/bearing options: the 18 source x-values plus six stops, crossed with 0 and three source inclinations. For each profile at fixed x, intersect the four strict conflict strips in y against each occupied square. Jump upward to the end of each conflicting interval until no collision remains, including the upper stop; append centers in nondecreasing y order. Profile tests can ignore earlier placements separated vertically by 1.416. The upper endpoint can never be passed. Retain up to 384 lowest-y branches keyed by current profile and coarse recent x and rise. This beam is **not exhaustive**; its logs, returned poses and actual donor-conflict edges are recorded. The proof below does not depend on the beam.

### Rigorous upper half of the two-tooth split

At any box through 14.999 (relaxed to 15), retain the 193 reset substrate posts plus T and #104/#105, all independently allowed ±.001 in x, y and radians. In y≥10.5, at most **four** more unit centers are possible, arbitrary bearing and no other restrictions. This proof here does not require S. With S also retained, the independent lower-half argument in the companion `astra63_birthbound212` gives at most eight additional centers below 10.5. Together this is 193+2 terminals+2 teeth+4+8=209. Our two hard 11 witnesses realize those counts. The lower-half proof is a separate dependency for the combined upper bound, not for the hard witnesses or upper half.

After snapping nominal centers to J=3,200,000 and sine/cosine components to D=100,000 per unit, geometry tests use integers. Signed 64-bit products suffice: projected center terms including D have magnitude below 2·16·J·D², and summed squared coordinate differences below 2·(16J)². Start with pitch 1/20 cells covering [0,15]×[10.5,15]. Disk and wall filters are outward; b/J=6500/J exceeds sqrt(2)·(.001+.5/J).

For each free orientation cover tan(θ/2) in [0,1] with k equal intervals. At u=(2i+1)/(2k), round the rational frame ((1−u²)/(1+u²),2u/(1+u²)) to D; the angular error before rounding is at most 1/k. The trial unit contains the parallel inner square using these rounded axes with half-coefficient h₁/J=.5−ceil(J/(2k))/J−.00002: its projected half-width on the actual axes is at most (h₁/J)(1+1/k+.000011), below .5. The analogous snapped held inner square uses h₀/J=.5−6500/J−.00002; its projected half-width plus translation is at most (h₀/J)(1+.001+.000011)+sqrt(2)·(.001+.5/J)<.5. The extra .000011 bounds two rounded axis components along a true normal.

If even these inner squares must intersect, so must the units. For integer normal v and perpendicular v′ against w,w′, the necessary SAT test on v or v′ is

    D·(max(|v·Δ|,|v′·Δ|) + ‖v‖₁·cell_uncertainty)
        ≥ h_v·‖v‖² + h_w·(|v·w|+|v·w′|).

Try both owners and retain every surviving angle mask. For two free cells, minimize the cross support over the other surviving angles, keeping an edge for either owner; pairs at possible distance ≥sqrt(2) are conservatively retained, while distance <1 is impossible. The cell diameter is always less than 1. A feasible five must yield a five-clique of distinct cells. For each potential vertex search its neighbors for a four-clique, pruning by greedy coloring; retain every participating vertex. Quarter every surviving cell and reopen all angle intervals with twice the resolution.

| Pitch⁻¹ | k | After disks | Surviving center cells | In a potential 5-clique |
| ---: | ---: | ---: | ---: | ---: |
|20|128|858|583|155|
|40|256|576|490|282|
|80|512|1094|962|0|

For the independent .685 spare test use the entire [0,15]², fixed nominal hosts (b=1 for center rounding), a radius .3425 trial disk and trial inner coefficient rounded down after multiplying h₁ by .685 and subtracting another .00001. No pair-clique test is needed: surviving single cells 16,7,2,2,0 in both hosts, starting with 64 angular bins. The hard lower gauge uses all 211 obstacles and the **smaller** nominal box, with 10⁻⁶ subtracted from the computed limiting side. A gauge is never counted as a unit.

### Mechanical checks

The two donor controls and eight returned assemblies are separately archived. All were exported as 1.0000002·center+10⁻⁶ with unit sides unchanged. Verify all pairs and walls and the pinned v20 decimal, Python, pandas default and pandas round-trip routes. Every assembly spans 14.993552425009376 (maximum parse), with minimum nominal pair gap no worse than −1.3e−14 and positive exported gap >1.99e−7. CSV order: original labels for source/reset; 193 substrate in source order then the listed returned poses for other arms. Per-file hashes in receipt.json. No n212 offer or score change.

Independent portable replay reproduced all ten CSVs and the receipt byte for byte, using 3.37 CPU seconds and 117,444 KiB peak RSS. The [companion capacity check](../astra63_birthbound212/README.md) contains the lower-region certificate and a separate whole-host minimum-departure bound.
