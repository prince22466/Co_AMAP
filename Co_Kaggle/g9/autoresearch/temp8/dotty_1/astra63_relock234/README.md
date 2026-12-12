# n234: a moved bottleneck is not necessarily a released one

**No narrower packing.** The pressure-guided choice did less damage than
the nearest-slack choice but did not beat doing nothing to the first
seed. A simple force-rerouting test would have rejected both selections
before either second solve. This pilot used only the user's pinned n234
layout. No external poses or publication.

## Reproduce from Co_Kaggle/g9

    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_relock234.run /tmp/replay234
    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_relock234.bypass /tmp/replay234
    for f in register first selection receipt bypass; do
        cmp autoresearch/temp8/dotty_1/astra63_relock234/$f.json /tmp/replay234/$f.json || exit 1
    done

Single thread, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, HiGHS through
SciPy. The two physical choices and first seed are frozen via SHA checks.
LP dual bases need not be unique, so this is not a cross-version claim.

## Controlled experiment

Read PREREGISTER.md and SECOND.md for the two decision points. The
preliminary diagnostic at .45 center radius predicted #13-183, but
the .65 preregistered window induced a different dual basis. The
expected-label assertion stopped before any physical treatment was fit.
The expectation alone was corrected: the .65 registered rule selected
#35-148 with reaction/deficit .83330373/.03402963. That was the only
first replacement tested. This is a reason to compare multiple pressure
certificates rather than treating one dual as a uniquely identified
force field.

All labels are zero-based. Each pair initially chooses the strongest
signed support, with normals kept fixed. A retained pair i,j imposes

    n·(p_j-p_i) >= (1+abs(cos(a_i-a_j))+abs(sin(a_i-a_j)))/2 + 4e-7.

Only pairs initially within 3.8 are needed: 3.8 - 1.30 sqrt(2) > sqrt(2).
Every saved arrangement is nevertheless checked against all 27,261
pairs and walls, with separate decimal, Python, pandas default and pandas
round-trip pinned v20 routes. The LP first minimizes enclosing side,
then sum of coordinate displacements within 5e-8 of that bound. The
reported side is the verifier's actual bounding square, not the LP box.

First exchange: #35-148 loses the vertical supporting direction by .010;
the oblique (.447261,.894403) face now separates them at 4e-7. The
strongest newly loaded one-hop contact is #41-46, not the forced pivot
itself and not an old tight contact. Its signed slack goes from .02041386
to .0000004, dual .50776788. Its x/y force components have magnitudes
.45414930 and .22710490. In the stage-one balance the old-face fixture
matters: opposed reaction 1.13539706 against 1.26944632 on the new face.
Ignoring that term would draw a non-equilibrated network.

The frozen widest-component paths through the new contact are:

    x: 107 69 70 71 72 57 51 46 41 35 148 158 166 175 184 196 228
    y: 138 30 31 32 33 34 35 41 46 51 57 72 71 70 69 74 81 87 92 204 218

Five of 76 menu entries lie on either path. The path rule selected a
turn one edge from the common segment, #148-158. Nearest-slack selected
#191-209. Both are 90-degree x-to-y switches, both lose their old face
by .010, and each gets exactly one extra fix. The first transfer and
every unselected signed support remain in place. Both second-stage
treatments use the identical first seed as the geometry for selection
and the displacement tie-break; all arms use the same donor-centered
movement bounds.

    arm              hard side         widths vs first  moved >1e-5
    S13              15.804554977482        reference
    first            15.848008850001             0
    unchanged        15.848008850001             0         0
    nearest          15.849467218818     +.001458369     156
    connected        15.848011503657     +.000002654      21

The unchanged control reproduces the first width. Its displacement LP
roundoff affects 30 CSV rows, at most 1.96e-14 per coordinate. Both
treatment LPs use the identical pre-control seed, not this re-solved
version, and the script checks its binary SHA before each. Both second
changes produce new contacts, but their new y normals carry zero dual
pressure in the returned minimum-width bases. The displacement fixtures
carry .14585052 (nearest) versus .00027845 (connected). The original
new bottleneck, #41-46, remains loaded at .50777 and .50779 respectively.
An altered wall identity, fewer moved centers, or a smaller deterioration
does not count as an improvement. The material gate is 15.799554977482.

## Why the apparent release failed

The incumbent pressure route #148 -> 158 -> 166 -> 175 imposes exactly
three unit pitches in x. A second retained route #148 -> 157 -> 165 ->
175 has identical endpoints and the same three x pitches. The first
carries .567774 before the coordinated switch; the second carries
.568020 afterwards. Breaking one branch did not reduce the necessary
horizontal span. This is an actual substitution of support inequalities,
not a new optimizer result.

## Post-hoc rejection check (no extra fitting)

bypass.py uses one replay of the first-stage dual to obtain nonnegative
multipliers, recorded in bypass.json. It never solves a candidate LP.
For each of the 76 menu edges independently, **omit its old supporting
inequality entirely**, adding no replacement. Keep the #35-148 oblique
support and require only that its old vertical support be lost or tied
in the wide and local cases. All other signed supports remain as chosen,
bearings fixed, no positive-clearance requirement. Thus any bounds apply
even if the second direction or gap requirement is freely redesigned
on that edge alone. This is not a bound for a different initial move,
rotated units, or a simultaneous change of multiple other supports.

Three substitutions can move pressure off a deleted edge: the three-pitch
pair above, #184->196->228 versus #184->195->228, and #206->191->202->
216->right wall versus #206->225->209->217->right wall. Each path is
checked to use only unit x inequalities and equal terminal wall terms.
Transfer the minimum available multiplier along the old path onto the
replacement, then discard any remaining multiplier on the omitted edge.
Other menu edges simply discard the old multiplier.

Physical SAT normals and costs are reconstructed from the normalized
angles by rational Taylor expansion through degree 24, then rounded to
integers at scale 1e11. The angle magnitude is below .8; series remainder
<1e-23. Unit-axis rounding contributes <=5.1e-12 per component, support
roundoff <4e-11; even with coordinate differences of 16 the 1e-8 outward
row guard covers these errors. The force multipliers need not be exact:
after rounding, sum the integer inequalities. If the result is

    D W + sum_i r_i x_i >= B,

subtract the maximum of each residual coordinate term over its allowed
interval before dividing by D>0. All checks use integer arithmetic
after the trigonometric enclosure and weight selection. Width floors
in bypass.json are rounded *downward*, in units of 1e-9.

    regime                                  excluded     minimum excluded floor
    centers anywhere in [0,16]^2              72/76         15.823506827
    +/- .85 per donor coordinate              73/76         15.833011649
    same, first old face lost by .010          73/76         15.844365620

At width over 16 the stated floors are automatic. Both selected moves
have wide floor 15.836648351 and strict floor 15.848002323. The three
unresolved local cases #30-138, #204-218 and #61-103 (also #58-112 in
the wide case) have not passed a feasibility test. No further moves
were fitted. A credible next selection rule should first discard moves
that still admit strong dual reroutes, then rank the unexcluded ones.

