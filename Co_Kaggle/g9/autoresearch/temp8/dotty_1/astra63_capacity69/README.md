# n69 | paid asymmetric pockets: all-bearing receiving bounds

This is a local necessary test, not a global packing bound or a new candidate.
Inputs are exactly the two sibling 64-pose assemblies in
`../astra63_synthesis69/{straight,stagger}/assembly_64_8.82219.csv`, hash-pinned.
No S13 n69 pose, historical donor or external seat is used for this test.

## Scope

All units have side 1, centers in the same lower-left-origin coordinates as the
inputs. Container side **at most 8.82220** (rounded outward from the material
8.822194655729746). A held role keeps its source center within **±.005 per
coordinate** and its source bearing modulo a right angle within **±.005 radians**,
independently. Any remaining unit may be anywhere, at **any bearing**, with no
rail assignment, seat order, previous identity, or nine-angle menu restriction.

The 42 stair posts are IDs 0–41. Each of the two opposite banks has 21 roles:
row lengths 6,5,4,3,2,1 for straight; 7,6,5,2,1,0 for stagger. Thus the
asymmetric pair exchanges three actual posts per bank without dropping one.
The two corner caps are IDs 42 and 43. Tilt register choices, exploratory
by small disk-residual area, are frozen here. The six-role straight subset is
**not** a superset of the five-role one.

    assembly   five held tilted roles     six held tilted roles
    straight   47 51 54 58 61             47 51 54 58 62 63
    stagger    45 48 54 57 63             45 48 54 57 60 63

For the five-register test with caps, we retain only 49 source squares.
**All 15 other original tilts plus all five prospective entrants** may be
entirely repositioned and reoriented. To reach 69, they must fit 20 genuine
hard units, not just 20 possible centers.

## Exact upper certificates

'L/R' are free count bounds per half, cut by x+y=8.82220. 'tips' are separate
upper bounds for free centers at x+y ≤ 3 and x+y ≥ 14.64440. They are **not**
additional slots. 'disk' is the same cover construction before the angular SAT
filter. All are upper bounds for the stated registers, not attained counts.

    assembly  tilts  caps  held   L  R  overall   disk  tips
    straight     5   held    49   9  9     67       70   2 3
    stagger      5   held    49   9 10     68       70   1 0
    straight     6   held    50   9  6     65       68   2 0
    stagger      6   held    50   9  7     66       67   1 0
    straight     5   free    47  12 10     69       73   5 5
    stagger      5   free    47  10 12     69       72   2 2
    straight     6   free    48  12  7     67       71   5 1
    stagger      6   free    48  10  9     67       69   2 2

So for either tested architecture, retaining just the five prescribed
registrations plus posts and both caps already fails. Keeping six specified
tilted registrations fails even **after releasing both caps without charging
them as held**. The five-register/free-cap result is inconclusive, not a
69-seat proposal. The paired tips are materially unlike each other: at five
stagger registers with caps the upper tip admits **no additional center at all**,
even allowing an arbitrary-bearing unit and all other free roles absent.
A new family must break at least one held role of each applicable exclusion
or move outside the guard. There is no claim this suffices.

## Why this is a proof

1. Grid boxes of side .0125 cover all possible unit centers in
   [.5,8.82220−.5]², rounding the final row/column outwards. A held unit
   contains the nominal-bearing square of side .995 centered at its actual
   location because .995 (cos .005 + sin .005) < 1.
2. First reject cells whose center cannot be at distance at least .5 from
   **each** held core, using upper bounds on absolute projected offsets and
   the exact point-to-oriented-square formula. This uses only the entrant's
   inscribed disk. The measured disk-only cover above is a control.
3. For each of 18 sectors centered 5° apart, an entrant at any orientation
   within 2.5° contains a concentric .959 square at the sector center, since
   .959 (cos 2.5° + sin 2.5°) < 1. Check its wall extents, then all four SAT
   axes vs each held core. For one nominal axis of bearing b and the other
   bearing a, the required distance in the axis b is
   (side_b + side_a (|cos(a-b)|+|sin(a-b)|))/2. Reject a cell-sector only
   if a wall is impossible or all four separating axes fail against one
   core, with outward rounding. Skipping remote rows can only weaken this
   test. Keep the **union** of cell survivors. A box contributes once per
   owning half, not once per bearing. A straddling box is admitted in both
   halves, a safe relaxation.
4. Any two hard squares have center distance at least one by their inscribed
   disks. Form groups of cells whose union has diameter strictly less than
   one. Each group admits **at most one** true center. Sort order and greedy
   grouping affect only sharpness. For each group check the 12 projection
   spans on axes k·15° modulo 180°. Each is strictly below cos(7.5°), including
   both box half-widths and guard. A vector of length ≥1 would project at
   least cos(7.5°) on its nearest such axis, a contradiction. Thus clique
   counts are integer upper bounds, without relying on search status.

All trigonometric constants are enclosed by integer intervals with denominator
10^24, a Machin bracket for pi and Taylor remainders. Center coordinates and
normal components use integer approximants within 10^-6; projections are
scaled by 10^12. For a held-center difference below 9 on each axis, the two
coefficient errors cost less than 18·10^-6, and the two held-coordinate errors
less than 2.01·10^-6; 22·10^-6 extra padding covers both. The .005 motion
and grid half-step are added explicitly. Diameter checks pay the full cell
width and the same generous arithmetic padding. Absolute projections and
squared distances stay below 10^15, safely within signed int64. Decisions on
separating equality favor the entrant, never a false exclusion.

Replay from Co_Kaggle/g9: `python autoresearch/temp8/dotty_1/astra63_capacity69/capacity.py`. Supply
`autoresearch/temp8/dotty_1/astra63_capacity69/trial` as its sole argument to regenerate proof.json.
Requires NumPy and normal Python assertions. No fitting, simulation, external
coordinates or upload occurs. No new physical geometry was created; four-route
checks of the two inputs belong to the sibling assembly receipts.

