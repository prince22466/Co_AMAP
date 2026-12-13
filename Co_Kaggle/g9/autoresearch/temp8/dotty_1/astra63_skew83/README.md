# n83: the skew tile is doing real work

Scope: S13 n83 only; zero-based square_id. No n82 donor. These are local
geometric statements, **not** a global bound or a score improvement.

* At W = 9.62975764863109 the tested role chart has capacity exactly 82.
  Removing #82 allows a physical 55-upright + 27-diamond control at
  9.621320602199253. No full-size 83rd tile fits anywhere at any bearing,
  even allowing simultaneous independent motion of the body and large
  changes of bearing as specified below.
* With the original terminal angles, W must exceed 9.63475764863108 for
  all 83. At L = 9.63475764863109 the entrant angle must lie strictly
  between .9402475318905 and .9402475318912 radians modulo pi/2. This
  brackets the source skew, not an ordinary diamond or an upright. The
  side bottleneck and the central run oppose one another.
* A score-oriented escape must leave the chart, e.g. change a loaded
  endpoint or upright anchor appreciably, split the endpoint bearings
  outside the allowed perturbation, or break the runs by moving the
  body. Freeing the 83rd tile or turning only interior tiles does not do it.

## Replay

From autoresearch/temp8, with the local common evaluator and pandas:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
    D=autoresearch/temp8/dotty_1/astra63_skew83
    python "$D/skew.py" "$D/trial"
    python "$D/audit.py" "$D/trial"

These commands compare receipts and CSV byte-for-byte; append --write
to regenerate. Source SHA256 is checked. Proof uses rational data and
integer intervals (K=10^18, outward division/product, cosine through
degree 18 and sine through 19 on [-1,1], error padded by 1/K, half-angle
reduction for larger arguments). K2 in a receipt means units of 1/K².
Only the control construction and parser checks need floating point.

## Allowed motion

Normalize to [0,W]²; reference centers are the source CSV centers plus
(L/2,L/2). Each of #0..81 moves independently by at most .046 in Euclidean
distance. #82 has **no center or bearing restriction**. No choice of SAT
axis is imposed a priori. The broad chart has just 17 bearing constraints:

* #0..5, #21..23, #52, #80 and #81 upright.
* #62 and #70 share A, #71 and #79 share B, #61 has E.
  A, B and E vary independently in [.735,.830] radians.
* The other 65 bearings are free.

The broad chart needs W > 9.63386 for 83. At the material gate this
also excludes a perturbed chart: move old centers by up to .040 and
independently perturb each constrained bearing by up to .0004 rad.
Indeed inscribe a square at the prescribed angle of side 1/1.0004 in
each square (cos d + |sin d| <= 1 + |d|), then dilate the whole layout
by 1.0004 about (0,0). The width stays below 9.63386 and each center
moves at most .040 + .0004 sqrt(2) 9.635 < .046 from reference.

For the sharp chart add #53 at A and take A=E=.7664290375532713,
B=.7610575066944557 exactly as in the admitted source. These stronger
claims do not use the perturbation extension.

## 1. Two long runs and the apparent axial bypass

Use u_a=(cos a,sin a), v_a=(-sin a,cos a), and U_a,V_a for projection.
Write h(a)=(cos a+|sin a|)/2 on the angles in use. For two unit squares
the separating threshold along a face normal is .5+h(angle difference).
All omitted signed alternatives in axis_pair are checked by projecting
the reference displacement and allowing .092 change. There are 190
angular bins of width .0005, not a sampled list of angles.

For #62..70 and #71..79 choose a line along their respective terminal
bearing, at the midpoint of the extreme interior transverse projections
relative to the nominal first center. chord() bounds offsets from that
line, including motion, by .19305 for the seven interiors and by <.5 for
both endpoints. A line at offset |b| <= .2071 cuts **every** unit square
in length >=1: at folded angle t in [0,pi/4] the length is sec t in the
central region and otherwise (h(t)-|b|)/(sin t cos t); the threshold
h(t)-sin t cos t is at least 1/sqrt(2)-.5. The endpoints have unit chords
centered on their projections. Each chord contains its own projected
center by the inscribed disk; projected centers are strictly ordered.
Disjoint interiors therefore require at least eight units of endpoint
advance. In the sharp chart #53..61 obey the same argument.

Let (c,s)=u_A and (M,N)=u_B. Upright stacks force x22,y23 >=1.5 and
x5 >=5.5. The only possible #23 to #62 separation is vertical, giving
(x62,y62)>=(h(A),2+h(A)) via the left wall. The #70 to #80 pair must
use u_A. The #22 to #71 pair must use u_B so U_B(79)>=2M+N+8.5.
For #79 to #81 both u_B and the axial x-face initially survive.

The axial branch gives x79 <= W-1-h(B) < 7.931 for W<=9.635. Then
y79>7.075 since otherwise |p79-(2,1)| <= hypot(5.931,6.075)<8.5,
contradicting the preceding run. But #5 to #70 forces
V_A(70) <= c(W-1)-6s-.5, hence V_A(70-79) <= 1.56c+1.931s-.5.
The two transverse steps #79 to #61 to #70 each cost >=1 in V_E:
they have positive V_E advance and |delta U_E|<.45. If a rise were
<1 neither longitudinal face could separate, and the second transverse
projection is bounded above strictly by cos t+.45|sin t| <= .5+h(t)
for bearing difference |t|<=.095. The #61 transverse face also fails.
Converting the upper bound to E with
V_E(d) = cos(E-A) V_A(d) - sin(E-A) U_A(d), d=p70-p79, gives <2
over every interval even including independent E and the allowed U_A
movement. Thus this bypass is impossible; #79 to #81 needs u_B.

## 2. Free corner budget

Define X=W-1.5-x80, Y=W-1.5-y81. Combining the runs and endpoint
separations with y80,x81<=W-.5 gives

    X <= W-2-s - [9-(W-3)s]/c
    Y <= W-3   - [9-(W-3)M]/N.

For D=W-3, T=W-2-Xcap, budget() proves strict positivity of
(9-Dt)^2-(T-t)^2(1-t²) on [0,1] by exact degree-four Bernstein
subdivision, giving X<=Xcap. Cauchy gives Y<=D-sqrt(81-D²).
These are independent bounds, not a forced common angle.

    W upper    Xcap      Ycap      Xcap²+Ycap²       Bernstein leaves
    9.635      .83624    .55415    1.0063795601        10
    9.63386    .833991   .551764    .999984499777      11
    9.629758   .825916   .543191    .977193701537      12
    9.561001   .691462   .400379    .638423041085      12

The last row is a conditional diagnostic only. At the material gate the
maximum possible radius is <.988532, short of the required 1 below.

## 3. Why an arbitrary entrant needs that radius

cover() exhausts [0.5,9.135]² by quadtree. On 361 leaves the farthest
point is strictly closer than 1-.046 to one nominal old center: two
inscribed disks must overlap. All remaining 15 leaves are contained in
[7.82,8.82] x [7.84,9.03], putting #80 NW, #81 SE, #52 NE and #61 SW of
the newcomer for every allowed displacement.

Write p=W-1-x82, q=W-1-y82, (C,S)=(cos phi,sin phi), H=(C+S)/2 with
phi in [0,pi/2). For each upright in its quadrant, SAT requires at
least one choice in the corresponding line, relaxed using the walls:

    #80: p<=X-H  or  q>=H    or  S(X-p)+Cq>=.5
    #81: p>=H    or  q<=Y-H  or  Sp+C(Y-q)>=.5
    #52: p>=H    or  q>=H    or  Cp+Sq>=.5.

The other entrant-axis projection is dominated by a Cartesian separation
in each quadrant. Suppose p>=H and q<H. Since X<1<=2H, #80 requires
its oblique choice, so q>=1-H (else the left side is less than
(S+C)(1-H)<=.5). Swap for q>=H. Thus either high coordinate implies
p+q>=1 and both >=1-H>.2928. This confines d=p82-p61 to the polygon
dx,dy>=0, dx<=1.135, dy<=.630, dx+dy<=1.323 by the displacement guards.
At its five vertices the squared distance to square #61, namely
sum over Z=U_E,V_E of max(0,|Z(d)|-.5)², is <=.234052<.25 by interval
checks. Convexity excludes the entire polygon by the entrant's disk.

Now p,q<H and #52 requires Cp+Sq>=.5. If #80 and #81 both take
their residual Cartesian choices, CX+SY>=1+SC>=C+S, impossible.
The #80 Cartesian and #81 oblique choices give p>=H-SCY by combining
#81 with #52. Then X+SCY>=C+S, contradicted by X<=.83624, Y<=.55415
and C+S>=1+.828SC. Conversely Y+SCX<=.97227<1. Hence **both** oblique
constraints are needed. Adding them gives SX+CY>=1, requiring
Xcap²+Ycap²>=1. The first row of the table alone confines phi to
(.9,1.07) by checking the values and derivatives at those two ends;
the remaining three rows rule out the entrant altogether.

## 4. Sharp chart: central run opposes the shoulders

For the fixed endpoints take X,Y on the right sides of the two bounds
in section 2. Put delta=phi-A and z=Cp+Sq, z'=Sp-Cq. Then
.5<=z<=1 and .5-CY<=z'<=SX-.5. Consequently

    U_A(82) = (c+s)(W-1)-z cos delta-z' sin delta
           <= (c+s)(W-1)-h(delta)+sin(delta) C Y.

#23 to #53 needs u_A; the central chord forces U_A(61)>=c+2s+8.5.
At W in [9.63475764863108,L], squeeze() checks via z,z' that the
V_A and V_phi projections of p82-p61 are both in (-1,0). Its U_phi
projection is smaller than U_A, so U_A separation >=.5+h(delta)
is necessary. Thus both functions must be nonnegative:

    side = SX+CY-1
    tip  = (c+s)(W-1)-c-2s-9-2h(delta)+sin(delta) C Y.

tip decreases over the whole bracket: derivative
-cos(delta)+sin(delta)+Y cos(2phi-A)<0. side increases up to the
split .94024753189112455. At W=9.63475764863108, the two upper
bounds at the split are -5603/K and -3265/K. This excludes every
phi and by embedding also all smaller boxes. The two analogous
one-sided tests at L give the source angle bracket above.

## Physical control

audit.py rebuilds the same 82 roles with three nine-diamond lanes
and both shoulder seats. Nominal width 7.5+3/sqrt(2), center dilation
1+3e-8 about the midpoint for clearance. In a 9.621321 box all
3,321 pairs have SAT margin >2.9999998e-8, wall margin >1.9889e-7,
and maximum old center displacement <.028. This chart cap is therefore
attained, not just a donor count estimate. The control and original n83
each pass all four local evaluator routes (decimal, Python float repr,
pandas default, pandas round_trip). The control is not a new n83.
