# n172: a rational two-axis shear joined across a diagonal center

**Reject this composition.** A useful +1 module must preserve the upright
seats it shares with the next module. The real three-piece union loses
eight squares relative to the center-only control. A guarded count bound
rules out the desired 172 even varying all 18 of the end-module shear
parameters. This concerns the *declared family*, not other packings.
No n171 precursor, no free fit or score offer.

## Why this test

At W=13.60968985328 the grid has 13²=169 units. A center carrying 25
tilted tiles costs 24 nominal upright seats. Two additional islands of
16 tilted units would each have to cost at most 15 seats on average for
a net +3. This tests an actual modular scaling mechanism: can three
regional gains stack without double-booking a shifted upright? It does
not assume isolated material counts survive assembly.

## Geometry

Use pitch g=1.0000001, inset f=.000001 and spare wall phase
δ=W−13g−2f. Nominal seat (i,j) has four optional upright centers
(f,f)+g(i+.5,j+.5)+δ(p,q) with p,q in {0,1}. A slot holds at most
one unit. The saved witness reads its assignments from 13 strings in
build.py; outer index i and inner index j, symbol 2p+q or a dot for
empty. These are output witness positions, not a prescribed fill for
the upper bound.

In the middle place a 5×5 rotated lattice of pitch g at 45° with
center (f+6g+δ/2,f+7g+δ/2). One end is a 3×5 panel with a single
central tab at (3,2) in the panel's own coordinates. Its rational
basis is a=(4,3)/5 and b=(−3,4)/5. Write

    z(i,j) = (.85,.85) + g [ i a + j b + (2.4,0) ] + s_j a + t_i b.

Allow independently variable s_0 ≥ … ≥ s_4 and t_0 ≤ … ≤ t_3,
all in [−.48,.48]. For i increasing, a smaller j gives at least
one pitch along a, and a larger j gives at least one pitch along b.
For equal i use b. This makes the whole end a legal 16-unit
shear, not a soft constraint. Place its opposite by reflecting across
x+y=W, a symmetry of the center. For the upper bound its slide
parameters need not equal those of the first end.

The exploratory local selection considered a 4×4 block and two
16-cell panel variants, comparing the signed phase directions by
linear separating-face feasibility against candidate seat modes.
The explicit nine slide values retained in the code are the stepped
panel witness. Its physical validity and the conditional cap below
are reproduced without a solver, imported poses or an infeasibility
assumption about the selector.

## Hard counts and the scaling failure

| Arm | Tilted | Individually available upright seats | Jointly realized | Total |
|---|---:|---:|---:|---:|
| Center only | 25 | 145 | 145 | 170 |
| End pair only | 32 | 133 | 133 | 165 |
| Center and both ends | 57 | 107 | 105 | 162 |

The square box measured from the exact saved coordinates is
13.60968775328 in all three cases. Minimum full SAT margin exceeds
9.99e−8 and the walls have positive clearance. All witnesses pass
the pinned v20 verifier directly, as Python floats, and through
default pandas and round-trip pandas reparsing.

At the fixed slides the mixed union has only 107 nominal slots with
any valid phase, versus 115 needed. Two disjoint pairs, (2,5)/(2,6)
and (7,10)/(6,10), have **every** available phase mutually conflicting.
At least two more seats must be surrendered. The explicit witness
attains the resulting 105, so this is not just a failed local search.

## Conditional bound beyond the selected slides

Use the central SAT mask first. For an axis seat and a 45° tile,
absolute x and y displacements both below .5+1/√2, and their sum
below 1+1/√2, imply overlap. For this mask, centers are rounded to
1e−8 and the 1/√2 term replaced by .70710, leaving much more guard
than coordinate rounding. In the two opposite 6×6 windows this
permits 33 nominal seats each, plus 79 outside. Thus the windows
must together retain at least 36 compatible seats.

Now bound each window separately under all allowed continuous slides.
Along each of the four face normals a,b,x,y a rational tile and an
upright require absolute projected separation at least 1.2 on at
least one normal. For each closed nine-dimensional slide box,
compute the exact interval of each signed projection via its center
plus/minus the sum of absolute coefficients times interval radii.
If a given tile's four upper absolute projections are below 1.2, the
mode is impossible everywhere in that box. Also prune boxes where a
tile cannot satisfy a wall. Count every seat with any surviving mode,
ignoring all remaining pair conflicts. This can only overstate the
number of usable upright seats.

Bisect a longest interval until at most 14 slots survive. Propagate
the monotone lower and upper bounds after each closed split. The
calculation uses integer projection units of 1/(10×10¹¹). The same
result applies to the reflected end since exchanging the coordinate
axes preserves all four modes. The two end calculations deliberately
discard cross-end constraints, permitting **18 independent shear
parameters**. The 2,923-node check closed all 1,462 leaves, 570
at the walls. The resulting limit is

    57 tilted + 79 other upright + 14 + 14 ≤ 164.

The useful screen for later assemblies is the joint footprint:
a candidate end must preserve comparable seats before and after the
neighboring module is introduced. Counting isolated panel capacity
would have missed both losses. Continuous non-wall-phase upright
positions, different incidences, other angles and moving the center
are not covered by this proof.

## Replay

To restore the checked witnesses and proof, run from G9:

```bash
D=autoresearch/temp8/dotty_1
tar -xJf "$D/n172_evidence.tar.xz" -C "$D"
```

Archive SHA-256: `3c60cdaf85c6682b9a612fda76556986b119251134a6c263e5c51b631fb272a0`.

From G9 with the local evaluator:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_tripod172
    python -m autoresearch.temp8.dotty_1.astra63_tripod172.build "$D"

Receipt SHA-256 89d2a3ecda6ba4ee5b3aac87349e2a27d6557c682b1a14c70702ec818eefdddc.

