# Exact multi-module resets

These are generated controls, not S14 offers. No source or contestant coordinates were read. Both widths tie S13 for practical purposes and neither has enough slack to survive the guard as a score improvement.

## Two diagonal channels: n331

The p=5 and p=12 square modules of side p+d (d=1/sqrt(2)), placed with origins (0,0) and (6,6), give 27 and 149; two transposed 6×13 upright wings close the frame. Mode 0 removes the only wing/room duplicate. Modes 1 and 2 remove the other wing corner and confronting upright caps, then close the join with a diagonal–upright–diagonal or all-diagonal return. Each has 331 units, width 18+d, 54,615 exact pair tests and 1,324 exact wall tests.

At W=18.684, retain the two standard opposing T17 upright banks (306 units). In the resulting fixed corridor, paired slits have half-width A=.684d and spacing 2d. For s≤d from the nearest slit and lateral displacement z, a center needs s≥d−A and |z|≤A−sqrt(.25−s²) for s≤d/2, or |z|≤A+s−d afterward. Each of the 16 interior cells sits within .486 of its midpoint, so at most one unit per cell. Each end area is L²−(L−A)²/2<3, L=(W−16)d, so at most two at either end. Cap 326 for these held banks, not for general packings.

## Three solid diamond modules: n628 and a scoped obstruction

Each solid module is a closed square of side 5 made from 25 touching units at 45°. Three have disjoint 8×8 label windows whose origins are (0,9), (8,0), (17,17). Delete the 24 upright labels strictly inside the radius-4 ring at each window, and offset the other 553 uprights with separate row/column resets. At W=22+5d the exact replay certifies all 628 (196,878 pairs, 2,512 walls).

For the specific family of m whole solid modules plus freely translated upright units in W=k+h, let h0=5d−3. For generic unit-grid phases (p,r) in (h,1)^2 there are k² markers; each upright takes one and each solid takes at least 24. Indeed both |x+y−Cu|<3+h0 and |x−y−Cv|<3+h0 contain at least seven consecutive transformed lattice labels and at least 24 parity-matched pairs. A layout of k²+m requires equality for every generic phase: each module must see 7×7 with opposite majority parity. At the midpoint phase this pins both diagonal center registers within q=h−h0 of opposite-parity integers; if q<0 equality is already impossible.

For h<2h0−1/2, the nominal centers of the marker diamonds are at half-integer coordinates; disjoint solid modules require their centers' nominal L1 separation ≥8 because 7+2q<2(3+h0). The complete radius-4 ring must be paid by upright labels. The radial diagonal is the only separating axis available at each ring label: the nearest exterior axial separation misses by H=2h0−1/2−h. Each of the eight rows has left and right upright ring labels requiring x offsets ≤h/2−H and ≥h/2+H respectively. Two active modules in a row would impose a strict decrease between those labels, while all intervening same-row occupied labels require nondecreasing x offsets. Analogously for columns. Thus k≥8m is necessary. For n579, k=24 is an equality case and needs additional analysis. It excludes k=16,m=3 (target n259) at W=16.570. It does not cover split modules, more nonuprights, or other orientations.

Run `node n331.js` and `node n628.js`. Predicates are exact integers/dyadics in Q(sqrt(2)); coordinates are scaled by eight. Decimal displayed widths are informational.
