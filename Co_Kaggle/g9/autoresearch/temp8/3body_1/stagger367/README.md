# The staggered four-row construction gives 364, not 367

The side W=52/√7 ≈19.654153 is **worse** than S13's scalar at 364
(19.571428571428662). It would improve 367 (19.667547420660810)
by about .0006992 in aggregate if three more squares fit. They do
not fit as uprights in the two declared ends. Other angles and
other regions are untested; no production layout or score.

Set D=W−17, p=√7/2, q=1/2, c=(p+q)/2, s=(p−q)/2.
Use u=cx+sy and v=−sx+cy. Place 136 upright units at the NW corner
with inward integer offsets i,j≥0, i+j<16, and reflect through
the box center for SE. Define tilted columns at u=3,…,13, with

    i=floor((u+.5−sD)/p), t=u−ip−sD,
    V=cD+iq+min(.5,max(0,(c/s)(t−.5))).

Each has four units along u,v, centers at v=V−.5−j for j=0,…,3.
Reflect columns 3,…,12 centrally, giving 21 columns since pW=26.
The formula follows a NW tooth and the opposite tooth one index
earlier; their u lag is qD−p>0, transverse width pD+q>4. The proof
of fit here is the explicit check of **all** walls and pair axes.

In the SW end u≤2.5 a new upright lower-left (x,y) must satisfy
cx+sy≤H=2.5−p. If x<1 it intersects the first NW bank column
horizontally, forcing y≤D<3. At most three such units fit: x
differences are <1 so their y differences must be ≥1. If x≥1,
H<2c and H<c+s imply x<2 and y<1, giving at most one. The four at
(0,0),(0,1),(0,2),(1,0) attain the count; reflect them at u≥23.5.
Both ends clear the columns simultaneously. This is only an upright
end allocation under these cuts, not an unrestricted chamber bound.

Run `sha256sum -c checksums.txt && python3 -B check.py | cmp - receipt.json`.
Uses only exact integers and fractions in the basis 1,√7.
