# n794: the four-wall load bypasses both mixed-angle junctions

**Result.** Deleting #154 and #250 entirely does not free the material
width. Only 100 other labels are needed for the obstruction. The registered
100-role chart admits at most 99 at width 28.676107141180640, and an
analytic, one-rail phase switch actually realizes those 99. Only **one**
conflict remains if the removed support #296 is put back. This is a local
support certificate, not a proof about arbitrary 794 packings, not a
793-square rollout, and not a score gain.

**Repeat** from Co_Kaggle/g9:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
    D=autoresearch/temp8/dotty_1/astra63_wall794
    python "$D/wall.py" "$D/trial"
    python "$D/audit.py" "$D/trial"

Both compare their receipts byte-for-byte; --write generates them. The only
poses read are n794 from the pinned S13 CSV. wall.py is a pure Python integer
interval calculation with directed rounding (K=10^14) and a Taylor remainder
for sin/cos. No solver results are premises. audit.py applies the pinned
v20 verifier to the existing full source and the detached support case, and
checks 4,950 pairs independently by interval SAT, plus the imposed box.
S13 n794 is 28.6811071411806401577... under decimal/Python/round-trip.
A default pandas read/write of this unmodified S13 group fails certified
non-overlap. All four routes pass the detached 99, side 28.676097971463552.

## Actual geometry covered

Labels are zero-based square_id. A and B have bearings .38491958427134 and
.40408842847393 radians respectively. Write (U,V) in the frame
u_A=(C,S)=(cos A,sin A), v_A=(-S,C); write (c,s)=(cos B,sin B).
h(t)=(cos(t)+|sin(t)|)/2 at the small angles here. There are 100 labels
in proof.json; neither #154 nor #250 nor any of their poses is required
in the following geometry. The central eight steps are #199 through #207
in order. Two nine-step U paths leave each of the first five centers to
#332 and #132. These paths share a large part of their supports. There is
also a four-step V path #332→309→130→131→132. Exact sequences and nominal
bearing groups appear in the short head, paths, core, post, angle and
rail definitions in wall.py.

There is **no absolute center cage** in the proof. The following relative
guards suffice; gate_check() verifies they all hold even with independent
.050 Euclidean motions from S13. Thus that simple near-source chart is
one special case. For nominal orientations, the certified bound is
W>28.680710. It remains a material no-go with independent rotations up to
.00015 rad from each nominal angle. For the latter, inscribe a unit
divided by (1+.00015) at the nominal angle, then scale everything by
1+.00015: cos(t)+abs(sin(t))<=1+abs(t). The result still fits in
28.680710 if the original did at the gate. The angle of #312 need only be
within .20 rad of upright. The actual folded source bearings on all other
labels differ from the nominal values by <3e-14 rad; for a near-exact gate
comparison use scale 1+1e-13 with width rounded up to 28.676107142.

* For a U path step require positive longitudinal displacement and
  |delta V|<=.949. On #199→191, #191→183 and #183→175 require delta V>=0
  as well. For V steps require positive delta V and |delta U|<=.949.
* The two ordered 19-unit upright upper stacks start at #330 and #324.
  Parallel leftward rails of 16 and 17 units start at #292 and #324,
  respectively. On each, preserve forward order, with consecutive
  transverse displacement <=.999 in absolute value. They cost a whole unit
  per step regardless of the stagger.
* On #278→199 and #132→330 the y difference is positive and the x
  difference in [0,.779] and [0,.949] respectively. On #207→324 y
  increases with |dx|<=.749. On #292→207 x increases with dy in
  [-.699,0]. On #330→312 x increases with |dy|<=.199.
* These guarded costs have slack for rescaling: .949 becomes at most
  .95, .999 stays below one, the four endpoint numbers become at most
  .780, .950, .750 and .700, and .199 becomes at most .20. The optional
  ablation inference on #293 and #311 below assumes #311 stays above
  and to the left of #293. This is not needed to exclude all 100 together.

## Why no change of face rescues the load

On a tilted step the separation threshold on any own axis of either square
is k=.5+h(t_i-t_j). All those bearings differ from A by <.022 radians.
For longitudinal displacement <=1.04, a competing transverse face projects
at most .95+1.04*.022<1 and a reversed face cannot work. Above that value
both forward projections exceed k. Thus the relevant choices are the two
forward faces; the proof does not freeze their owners. On a U step the
advance costs at least k-.95 max(|t_i-A|,|t_j-A|). On the three sign-guarded
steps above, both angles are <=A, hence nonnegative delta V makes the cost
at least k. The four V steps from #332 to #132 all cost one exactly.

### A shared right-hand limit

At #132→330 the frame step needs either a full vertical separation,
y132<=Y=W-19-h(A), or the u_A face. In the first case let
P=min(U332,U132). By the right wall x332<=X=W-h(A) and the four V steps,

    P <= U332 <= (X+S V332)/C
    V332 <= V132-4 <= (Y-S P)/C - 4
    hence P <= R = C X + S Y - 4 S C.

In the second case the horizontal chord of #312 through #330 is at least
one long, so x330<=W-1.5. Its order is guaranteed by the inscribed disks:
at |dy|<=.20 its center must be >.97 to the right, whereas the chord
midpoint departs from its center by <.05 in x. The u_A face implies
P<=C(W-1.5)+S(W-18.5)-.5-h(A), **.11360784 tighter** than R.
The other faces either imply vertical separation or cannot separate here.
For each k=199..203 let f_k be the smaller of the two U path costs to the
terminal pair. Consequently U_k <= R-f_k whichever terminal is limiting.

### A monotone fan, not a fixed-normal stress

The bottom #278→199 guard forces y199>=1+h(t199): even the oblique
u_199 projection with dx=.780 cannot reach k at a smaller vertical advance.
At the other end #292→207 implies x207>=16+h(B), because dy<=0 and the
possible v_B projection cannot reach k at |dy|<=.7 for a shorter x step.
#207→324 gives either y207<=W-19-h(B), or the v_B face. Thus

    v_B dot p207 <= E = c(W-19-h(B))-s(16+h(B)).

The tilted alternative uses x324>=16.5 from the second leftward rail,
reducing the cap to c(W-18.5)-16.5s-.5-h(B), **.03166631 tighter**.
These cases also handle possible wall-load changes, not just small
reorientations of one interior link.

For each central step k→k+1 let d_k be the bearing of whichever forward
separator was used minus A, and m_k=tan(d_k). Its V rise is at least

    (.5+h(t_k-t_(k+1)))/cos(d_k) + m_k (U_(k+1)-U_k).

Set m_198=-S/C and combine y199>=1+h(t199) with the eight rises. Every
possible sequence of slopes is nondecreasing. After telescoping, all
internal coefficients m_(k-1)-m_k are nonpositive and vanish past #203.
Substitute R-f_k for U_k at precisely those five possible costs and
multiply by cos(B-A) to lower bound v_B dot p207. There are only eight
distinct choices of the mixed separators #199→200, #201→202 and #202→203.
Even the best branch (100, high-index owner on the first link only) exceeds
E by >.00677713 at the gate, or >.000002045 at 28.680710.
Other orientations, changed order or wider transverse displacements are
not excluded.

## The physical switch and what it costs

The lower 16-unit rail uses #296, a direct neighbor of #250. It is not
legitimate to infer that removing all the neighbors keeps the same bound.
With this rail broken, the v_B alternative above is still impossible. At
source bearings the vertical case now requires x207 and thus #292 and
#293 to slip left by at least .00677713364/s > .01723668 relative to their
registered wall positions (tiny origin normalization aside). The intact
upper rail still enforces x311>=13.5. So #293→311 must separate in y,
gaining the missing .00263871918 in that direction.

audit.py tests that exact change without invoking a fitter. Reduce width
by eps=.00501 and translate the eastern fan and frame (-eps,-eps).
#199..202 instead move left by (1+tan A)eps+.00010 at original height.
#203..207 pay a further left shift eps cot(B) and move down eps, holding
the v_B step. Give #292..295 the total .01885567978 left shift and bring
#311 onto the y=width-18.5 line, level with the upper rail. A 3e-8 outward
center expansion makes the isolated contacts strict before testing.
The #293→311 x separator now fails by .01885565, with the y separator
positive. Over all 100 roles **only #295/#296 collide**, by .01885565.
Omitting #296 gives 99 real, labeled squares with minimum SAT margin
>2.99998e-8. This attains the claimed local maximum; removing further
neighbor labels just leaves a subset. Nothing here pays for replacing
#296 or the unexamined exterior. No full-size candidate was generated.

