# n41: a real two-edge load break, and the new load that stops it

Board e6b961a. **Park. No score offer.** The dual switch breaks both branches of route B with all 41 squares present. It replaces that obstruction with a longer transverse chain. Four-route hard side 6.951310813154395 is 0.02461772 above S13 (6.926693094468808), despite lying within 5.66e−7 of the exact lower bound for the new support system. The material test is 6.921693094468808. This is not a packing optimum over unrelated contact arrangements.

## Construction and matched controls

Use S13 labels unchanged. #0–25 remain upright, #26–35 share α, #36–40 share β. Write N=(c,s)=(cos α,sin α), V=(−s,c), X=(d,e)=(cos β,sin β), Y=(−e,d). An arrow i→j on a named normal means its signed center advance is at least the sum of the half-supports. The old paths from #31 to #27 each require advance 2 on N. Switch #31→29 on N to #29→31 on V; simultaneously switch #30→27 on N to #27→30 on V. Those were the two near alternatives, short by 0.00793145 and 0.17305057 at the source. The stronger lower diagonal is needed because #8→26→27→30→32→34 now travels *five* pitches. #34 must in turn remain below #38→36→7 on Y.

One 3-equation solve for the intersection of the first three bounds below picked α≈43.5001944°, β≈42.1517100°, far outside the previous local chart. At those same angles, solve one translation LP per arm. Every start-pair with strongest projected separation below 2.1 retains a specified signed support, except the two toggles. A selected face has 1e−7 margin, and the rejected alternative must actually fall short by ≥.001. All 41 centers can move. The four physical outputs are checked separately against all 820 SAT pairs and all walls, not just the LP subset. No staged omissions, inflations or proxy entrants.

| Switches | Four-parser worst side | N margin, #31→29 | N margin, #30→27 | N₂₇−N₃₁−2 |
|---|---:|---:|---:|---:|
| neither | 7.0680812052 | +.0000001 | +.0000001 | +.00226449 |
| #29 only | 7.0071516729 | −.264243 | +.0000001 | +.0000002 |
| #30 only | 7.0600338691 | +.0000001 | −.013641 | +.0000002 |
| both | **6.9513108132** | **−.274628** | **−.274628** | **−.274628** |

In the last arm both new V faces are tight within 1.01e−7. #27 and #30 no longer support each other on N. The assigned LP side is 6.951311013154391 before removing wall padding. Largest center movement in this arm is 0.117818. Minimum wall and pair margin per arm exceed 9e−8. Pinned v20 decimal, Python repr, pandas default and pandas round-trip all passed for each CSV. The table compares arms at the same new angular pair, **not** optimized widths of the controls. Both single cuts retain B even at these angles.

## Exact support floor, including both angle orders

Use subscripts for center projections. The assumptions are the 34 arrows in cross.py/check(), each verified on the dual pose. No center displacement restriction. Let h=(c+s)/2, j=(d+e)/2, k=cos(α−β), r=sin(α−β), K=(1+k+|r|)/2; Y=rN+kV. For 0≤α,β≤90°, the walls and the three paths

    #8→26→27→30→32→34 along V
    #2→35→34 along N, with #0→1→2 above the floor
    #34→38→36→7 along Y

require

    V₃₄ ≥ −s(w−1)+c+4.5 = B₈
    N₃₄ ≥ c+3s+1.5
    r N₃₄ + k V₃₄ ≤ d(w−1)−e−1.5−K.

When α≥β, substitution gives the first necessary inequality:

    G = k[(w−2)(c+s)−5] + r[(w−4)s−2] − 2 ≥ 0.

A second load enters from #31→30→22 along N and #5→31 vertically. The upright rails (#22→18→13 and #22→21→20→19) force N₃₁≤c(w−3)+s(w−4)−1.5 and y₃₁≥1+h. With #31→32→34 on V,

    c(V₃₄−B₈) ≥ D = 2(s−c)+2sc−s²(w−5),
    cG−kD ≥ 0.

The independent #2→40 vertical step gives y₄₀≥3+j. From #40→39→38→24 on X with #24→20→16→11 and #24→23 upright rails, X₄₀≤d(w−4)+e(w−2)−2.5. Since x₄₀≥j, both orders require

    (w−4)(d+e)−3−de−e ≥ 0.

For β≥α instead, N₃₄≤c(w−4)+s(w−3)−.5 from #34→9 on N with #9→21→17→12 and #9→24→23 upright rails. Use this upper bound in the term with r≤0 and expand K with |r|=−r. This requires

    k[(w−2)(c+s)−5] + r[2s−(w−5)c+1] − 2 ≥ 0.

At **w=6.95131024807** these systems are infeasible. A smaller side could be padded to this width. Substitute t=tan(α/2), u=tan(β/2) in [0,1]², clear only positive denominators and use exact integer Bernstein subdivision. The four residuals have bidegrees (4,2), (6,2), (0,4), (4,2). All 630 leaves close, maximum depth 74. Leaf records [depth,t_index,u_index,forward_reason,reverse_reason] use zero-based residual IDs, 4 for the wrong side of t=u. First split u, then t, alternating. If all coefficients are negative, the whole cell violates that requirement. The code imports only the arithmetic helpers to_bern and halves from the earlier cycle study; the cuts and loads here are new. No LP success or failure is used to prove this bound.

A useful corollary excludes small independent rotations preserving the registered signed links, not just exactly common bearings. Let each tile turn by ≤.00035 rad relative to its nominal bank (including uprights), with the corresponding signed separating face of the designated owner still valid on every arrow. Its dot product changes by ≤8.39·.00035, since centers in a side ≤S13 have distance ≤√2·(S13−1)<8.39. Owner support stays .5; the other support changes by ≤.00035 since the relative rotation changes by ≤.0007 and unit half-support is .5-Lipschitz. Thus nominal projections lose <.0033 each, walls lose ≤.000175. Shrink nominal sides to .9967, preserving the required arrows and walls; rescale to unit side. This would meet the forbidden inequalities at S13/.9967<6.94963. This argument uses only the arrow system and does not assume unlisted nominal pairs are collision-free. If every registered link has center distance ≤1.4 (actual maximum 1.36544), the same proof allows .00135 rad deviations, since 2.4·.00135<.0033.

## Replay


Extract `n41_close_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `7d76281a718f9b66d05536e308b49c870c883d7c44b61beb844ced232b13811e`.

From G9 with the pinned evaluator:

    python -B -m autoresearch.temp8.dotty_1.astra63_cross41.cross autoresearch/temp8/dotty_1/astra63_cross41/replay
    cmp autoresearch/temp8/dotty_1/astra63_cross41/receipt.json autoresearch/temp8/dotty_1/astra63_cross41/replay/receipt.json

The code sets one CPU thread. Typical runtime ~1.4 process CPU seconds including four-route audit and proof. Alternate LP versions can choose different tie points. No outside poses, shared board, PR or upload changes.

