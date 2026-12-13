# Two solid 8×8 diamonds cannot reach 584 at side 24.68

**Claim.** Put two solid 8×8 squares turned 45° anywhere in an axis-aligned square of side W ≤ 24.68. Even allowing *arbitrary positions* for the remaining axis-aligned units, at most **455** upright units fit. Thus two solid 64-tile cores plus upright exterior give **at most 583**, not a construction attaining 583. Boundary contact is allowed.

**Why test this?** The owned n148 record uses an 8×8 turned grain with 84 upright units. Combining the *counts* twice and adding two 12×12 arrays suggests 2·148 + 2·144 = 584 in a hypothetical 19+4√2 ≈ 24.656854 square. This would beat the **legacy S9** side 24.6766362980 in `gaps.csv`. The two placements cannot actually close. This proof assumes the two solids, not archived coordinates: it does not treat near-touching CSV units as a filled body, nor does it cover arbitrary new tilted units or gaps between tiles. Input hashes and the exact two comparison scalars are in `receipt.json`.

## 1. Saturation pins both cores

Embed any smaller box in [0,24.68]². Each solid is an L1 ball (|x−cx|+|y−cy| ≤ radius) of radius 4√2. Work only with the smaller concentric solid balls of radius **R=5.6**. Assume 456 upright outsiders; if there were more, discard the excess.

For phases α,β in (.68,1), take the 24² markers (i+α,j+β), 0≤i,j≤23. Generic means avoiding markers on any supporting line of the units and balls. The excluded phases are a finite union of line segments in this bounded box, so generic phases are dense. Each upright unit contains **exactly one** such marker.

A marker inside a ball must satisfy

    |(i+j) − (cx+cy−α−β)| < R,
    |(i−j) − (cx−cy−α+β)| < R.

Conversely every pair of integers of the same parity satisfying these inequalities gives a marker, since the entire ball lies in the box. Each interval has length 11.2, hence contains 11 or 12 integers. Even the least expensive case costs 6·5+5·6=60. Twelve in one interval costs ≥66; eleven in both with middle integers of the same parity costs 61. Since 456+2·60=576, **every** generic phase must have exactly eleven per interval with opposite-parity middle integers, in both balls. No marker is spare.

An interval with eleven integers and radius R has center within 6−R=.4 of its middle integer. The possible centers of the first interval range over a span of radius .32 around cx+cy−1.68, and those of the second around cx−cy. By density their closed ranges lie in the union of closed .4-bands about integers. These bands are separated by gaps, so each connected range stays in one band. Thus cx+cy−1.68 and cx−cy are within .08 of fixed opposite-parity integers. Inverting the two sums, each ball center has L1 distance ≤.08 from **(p+.34,q+.34)** for integers p,q. Here max(|x+y|,|x−y|)=|x|+|y|.

Walls force 6≤p,q≤18. Let d,e denote the two absolute index differences. Disjoint interiors require center L1 distance ≥11.2, so d+e ≥ ceil(11.2−.16)=12. By reflecting either axis and exchanging axes when necessary, take the indices of B to be (p+d,q+e) relative to A at (p,q). Such symmetries preserve the grid of index centers and the phase range.

## 2. Boundary labels force both displacement signs

Fix a generic α,β each within .001 of .84. Relative to a ball's index, the ideal offset of marker (i,j) is r=(i−p+½,j−q+½). The actual offset differs in L1 by <.082. Thus labels with |r|₁≤5 are inside, and |r|₁≥6 are outside that ball. A label outside both balls must be owned by an upright unit. Write its center as marker + θ, where each |θ|<½ componentwise.

If |r|₁=6, each |r| component is at most 5.5. Both coordinates of the unit center relative to the ball have magnitude <6.082, below R+.5=6.1. Therefore neither coordinate alone can separate the unit from the ball. In detail, for center offset z, the minimum L1 distance from the ball center to the unit is the sum of max(|zᵢ|−½,0). To reach R both terms must be positive, so |z|₁≥6.6. Each zᵢ has the sign of rᵢ: a reversal starting at |rᵢ|≥½ would leave |zᵢ|<.082. Hence the two signed displacements sign(rᵢ)θᵢ sum to >6.6−6−.082=.518. Each is <.5, so **each exceeds .018**.

In any contiguous horizontal run of upright labels, θx is nondecreasing left to right. Adjacent centers differ by strictly less than 1 vertically and by 1+θx(right)−θx(left)>0 horizontally. Separation requires that horizontal distance to be at least 1. Likewise θy is nondecreasing upward in each vertical run.

## 3. Shared row or diagonal collision, with no case left over

**One gap ≤11.** Choose that gap as e. For 1≤e≤11 let a=max(0,e−6), b=e−1−a. For e=0 let a=b=0. Both are in [0,5]. Row j=q+a has ideal absolute vertical offsets a+½ from A and b+½ from B. Consider the inclusive sequence of column labels

    i_A = p+5−a, …, i_B = p+d−6+b.

They are in [0,23]. The difference i_B−i_A=d−11+a+b is d+e−12≥0 for e>0 and d−11≥1 for e=0. All these labels are outside both balls: the left endpoint is at ideal L1 distance 6 to the right of A and the right endpoint is at distance 6 to the left of B, with distances nondecreasing away from the respective endpoints. Thus the same upright run must start with θx>.018 and end with θx<−.018, impossible even when the two endpoints coincide.

**Both gaps 12.** The only remaining index centers are (6,6) and (18,18). In the index block [6,11]², the row from (6,11) to (11,11) and the column from (11,6) to (11,11) lie outside both balls. Their first labels have ideal L1 distance 6 to A. The forced signs propagate to give **both components >.018** at (11,11). For B the reverse runs from (17,12) and (12,17) toward (12,12) lie outside both balls and give **both components <−.018** at (12,12). Only the named runs, not every label inside the enclosing index blocks, are used. These are distinct upright units at diagonally adjacent markers. Each actual coordinate difference is 1+θᵢ(B)−θᵢ(A), strictly between 0 and .964. Their interiors overlap in both dimensions. They cannot escape by shifting together because the signs were forced independently by the two distant boundary runs.

## Replay

From this directory, `python check.py | cmp - receipt.json` verifies the rational inequalities, including all twelve shared-row index-gap cases. `python check.py ../../.. | cmp - receipt.json` also authenticates the earlier `gaps.csv` and `research_astra_solver/sitepairs149/receipt.json`. This is an algebra check of the argument above, not a pose search or a new metric run.
