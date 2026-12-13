# n147 all-center 45-degree bound with the 108 banks fixed

Use the exact 146/147 controls from `n147_shifted_rows_and_stagger.js`. This proof is for W0=10.5+3d, d=1/sqrt(2), retaining the 108 upright bank roles: T9 NW, T10 SE, T2 SW and anti-diagonally reflected T3 minus (2,0) NE. All 39 proposed further 45-degree squares have free centers. It does not impose the known row positions.

Let q=x+y, q'=2W−q, v=x−y. A unit upright bank tile and 45-degree tile have the native SAT necessary displacement |dv|≥min(1+d,1+2d−|dq|) when |dq|<1+d (and the transposed relation). The NW tip comb at q=W−8+2i, i=0..8, with center v=−(W−10)−1, forces v>=−1.5−d within coverage |dq|<=1, since its down-set fills the NW side at the same q. Outside coverage q or q' is below W−9 and the same follows from walls. Similarly SE T10 yields v<=.5+d.

Partition into low v<=−.5−d, middle −.5−d<v<−.5+d, and high v>=−.5+d. Their widths are 1, 2d (open), 1, so same-band q spacings >=2d. The SW/NE required q/q' front pairs are:
- Low (2.5+d,2.5+3d), using local U(0,1),(0,2).
- High (1.5+3d,3.5+d), using local U(1,0),(1,1).
- Middle (2+2d,3+2d), using SW bank v=±1 and NE v=0,−2.

An opposite q separation is impossible in SW by the wall q>=2d; in NE it would require q'<=2.5−d then |v|<=q'−2d<.4, colliding with U(0,0). All three front totals 5+4d, so at most 13 in a band. At 39, all first and reflected-last q lie between their front lower bounds and lower bound+epsilon, epsilon=2W−24d−(5+4d)=16−22d. High first is within epsilon<d of SE tip q=W−9=1.5+3d forcing v<=−.5+2d; its q from middle first differs <=epsilon+d−.5<2d. Thus middle first must v<=−.5. Mirrored NE low last near NW q'=W−8 similarly forces middle last v>=−.5.

Then |dv|<=.5 against SW U(0,1) and reflected NE U(1,1) implies middle qfirst>=3+d and q'last>=4+d. Their sum >=7+2d exceeds the available 2W−24d=21−18d. Hence max38 tilted extras, exact146 overall. Arbitrary bearings or departures among those 108 U are not covered. No score gain.
