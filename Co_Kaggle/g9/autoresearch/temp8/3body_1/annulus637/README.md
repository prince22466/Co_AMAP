# Four wall switches keep 636; the two-bearing outer ring cannot reach 637

The generated layout and all 15 nonempty switch masks are legal at
W=13+18d, d=1/√2. They give no score improvement. To beat the n637
scalar 25.7434696483342 at this width would save about .000616 but
requires an extra unit. No incumbent geometry, fitting or submission.

## Controls

Inside [0,W]² use u=d(x+y−W), v=d(y−x). In each physical corner
place T12: upright cells at integer inward offsets i,j≥0, i+j<12.
Each has 78 units, **312 total**. Tile [−9,9]² in u,v with 324 units.
The wall test is |u|+|v|≤Wd; every bank support clears the central
square since (W−13)d=9. Adjacent arms have length sum 24<W.

Each of the central square's four extreme corner units sits by a
different physical wall. Independently replace it with an upright
unit centered along that wall, flush against it. The opening at the
wall is W−24>1. For example, the old apex clearance is h=(13−18d)/2.
The two nearest retained diagonal centers differ from a switched
center by d along the wall and h+2d−.5=6−7d>1 inward, enough for
mixed separation. The checker verifies every wall and pair directly,
including the other wings, in doubled coordinates a+b/√2. Initial
bookkeeping used 66 instead of 78 per T12; the correction changes
the subtotal, not any cell coordinates.

## Replacing the complete outer ring

Keep the 312 banks and only the central [−8,8]², so **568 held**.
Allow arbitrary centers in the remaining region, bearing either
parallel to u,v (A) or upright in the host (D, an L1 ball of radius
d in u,v). No arbitrary-angle or released-core claim is made.

Consider the positive u boundary. The bank tips at u=9 occur at
v=(2j+1)d, j=−6,…,5. A tip at t excludes u>9+|v−t|: both inward
world coordinates to that corner are then smaller than those of
the tip, inside its occupied rectangle. Outside |v|=11d the wall
u≤Wd−|v| supplies the opposite slope, meeting 9+|v|−11d at |v|=12d.
Thus throughout the box the free u is at most
9+d−dist(v,2dℤ). This also holds beyond 13d where the wall is ≤9.
On an interval of length one, the distance attains at least .5.
Hence A centers have u≤8+d (subtract another .5 for halfwidth);
D centers have u≤9 by their outermost tip. Symmetry gives all signs.

* **Open side:** |v|<8, u>0. Clearing the core forces A centers into
  8.5≤u≤8+d and D centers into 8+d≤u≤9. Two A need |Δv|≥1.
  Two D need |Δv|≥2d−(1−d)>1 by L1 separation. A mixed pair must
  satisfy |Δu|≥.5+d or |Δv|≥.5+d or |Δu|+|Δv|≥1+d. Thus it too
  needs |Δv|≥.5+d, as |Δu|≤.5. The open length 16 fits at most 16.
* **Corner:** u,v≥8. Two A cannot separate within [8,8+d]². A D
  center must have u+v≥16+d to clear the core. Its depth from the
  top host wall is therefore ≤W/2−d(16+d)=6−7d<1.5. Its upright
  unit intersects the open outermost wall strip and so its entire
  horizontal interval fits the opening W−24<2. Depths differ by
  less than 1; two D cannot fit. Each D center also has u,v>8:
  equality in one forces |u−v|≥d, i.e. horizontal displacement ≥.5
  from the wall midpoint, while the opening permits only (W−25)/2<.5.
  In a mixed pair each coordinate difference is ≤1. If D is larger
  in both, the L1 difference is ≤18−16.5=1.5, since A must clear
  the core on at least one axis. If A is larger in both, it is ≤d.
  For opposite order it is strictly below 1+d since D has both
  coordinates >8 and A has both ≤8+d. All mixed separators fail.

Together these regions cover every admissible center. The maximum
is 4·16+4=68 returning, attained by the controls. Thus the specified
family has exactly 568+68=636, not 637.

Replay with Python 3 and assertions enabled:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
