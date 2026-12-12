# n234 gate: pay for the actual separator, not just the label

Prerequisite: the adjacent astra63_support234 proof. Same n234 source
and W <= 15.799554977481999. This gate performs **no fitting** and reads
no other pose source. It can reject proposals; it never certifies a
candidate. The original 83 role sets are kept intact.

## Decision

* Of C(143,3)=477,191 triples, exactly 1,392 (0.292%) hit all 83
  constraints. They factor as **one of #203, #205 or #226, times the
  same 464 pairs**. Every triple must free a seat in that corner.
* If the other registered roles stay in the large chart, even arbitrary
  spins of that selected seat require the following center travel, in
  units of one square side. The other two exceptions are ignored by
  this corner bound, not assumed cooperative.

      necessary travel    role    triples    angular leaves
             >.285         203      464           292
             >.80          205      464           391
             >1.01         226      464           108

  These are proved lower thresholds, not exact escape radii. Thus zero
  triples survive a .285 budget. A .50 budget by itself leaves only
  the #203 family *unresolved*, not feasible.
* Conditional background test, separate from the 143-role proof:
  keeping #207 within .032 of its source (at any bearing) raises #203's
  requirement to >.60. Also keeping #2 within .032 raises it to >.80.
  Accordingly zero triples survive a .80 budget with these two guards.
  A proposed .50 #203 move must also pay for **>.032 at #207**.
* The four small-shift blades alone require 16^4=65,536 possible
  minimum selections (one exception per blade). Under the **intersection**
  of the charts, only 2,726/65,536=1363/32768 (4.16%) also hit all 83
  large-chart constraints. Every one selects #132, #150, #168 or #186
  as the sole exception in its own blade, and that seat must move >.70
  regardless of its new bearing. Zero quartets survive the joint .70
  budget. This is not a four-exception exclusion for the large chart alone.

## Replay and use

Run from Co_Kaggle/g9. No third-party dependencies. The parent
proof is hash/data checked and regenerated before selection.

    export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
    D=autoresearch/temp8/dotty_1/astra63_support234_gate
    python -m autoresearch.temp8.dotty_1.astra63_support234_gate.gate "$D/trial"
    python -m autoresearch.temp8.dotty_1.astra63_support234_gate.check_policy
    python -m autoresearch.temp8.dotty_1.astra63_support234_gate.policy --keep207 203:.50 204:.10 123:.10
    python -m autoresearch.temp8.dotty_1.astra63_support234_gate.policy --small 8:.70 14:.70 132:.70 222:.70

gate.py compares all three outputs byte-for-byte; --write regenerates.
triples.csv lists every minimum large-chart cover plus a pair of surviving
lower prefix IDs (zero-based, order in gate.py). quartets.csv lists the
joint four-role covers, one column per blade. JSON suffix K denotes
1/K units with K=10^18. policy.py accepts ROLE:MAX_TRAVEL for the
registered exceptions. An unlisted role must obey the chosen chart.
The optional two background constraints are flags, not 143-role inputs.
An unresolved response is not a positive test.

**Scope.** Reference points are the S13 coordinates plus
(7.9022808220337,7.9022808220337), same lower-left frame as the parent.
Travel is Euclidean distance from that reference. In the large chart,
all unlisted registered labels stay within .0137 and within .000010
rad of the parent's nominal bearings modulo π/2. For --small they
stay within .006 and .000001 rad, respectively. All selected roles have
free bearings. Counts are by labeled support role; arbitrary retilings
outside these charts are not excluded. If old roles can disappear and
be replaced by distant entrants, a small travel budget does not describe
that operation and the corresponding test must not be used.

As in the parent, inscribe squares of side 1/(1+e) at the nominal
bearings for nonexceptions and at actual bearings for free roles;
magnify about the origin by 1+e. In the resulting unit-square problem,
W <= 15.79972, retained shifts <=.014 and each free radius is padded
by .0003. The narrower joint blade calculation uses W <=15.799571,
retained shifts <=.0061 and free padding .0001. No stationarity
assumption is needed beyond the explicit chart.

## Why the movement gate is sound

1. **Combinatorial screen.** Each label gets the bit mask of the
   certificates it misses. A set survives exactly when its bitwise AND
   is zero. The script exhausts all pairs and triples. For every triple
   two intact paths end at #6 and #7, before #203. Neither #192 nor #212
   can be selected. These facts are checked for every row, not inferred
   from the number of labels.

2. **The two simultaneous loads.** In the parent lower grain frame
   U=(cos a,-sin a), V perpendicular, each blade starts at i, pays
   the parent U advance d, then a prefix of n steps to #6 or #7.
   That endpoint needs U·p >= U·P_i-.014+d+n. The weakest prefix
   over all paths still requires U displacement >–.003190 for both.
   If #203 is retained it needs one more step and the same displacement
   bound. If #205 is the selected seat, the retained #203→226 face and
   the right wall force y226 <2.49747. If #203 moves, #212→205→226
   forces y226 >=2.5. If #226 moves, #212→205 forces y205 >=1.5.
   These statements use only retained links.

3. **Continuous center and bearing.** For each free seat, partition the
   full folded bearing interval [-.7854,.7854] adaptively. At each node
   start with its displacement box intersected with the relaxed walls.
   For retained neighbor j and every signed candidate or neighbor face
   normal n, a separating displacement z must satisfy

       n·z >= .5 + h(theta-theta_j) - n·(P_i-P_j) - max(-n·shift_j).

   The last term uses the smaller of the radius bound and the relevant
   U,V or wall-coordinate support box above. Neighbors may even take
   inconsistent shifts across tests: this only enlarges the relaxation.
   For interval n, use its component midpoints and subtract a further
   R times the sum of the worst component deviations on the right.
   All eight alternatives are unioned, then intersected across neighbors:
   #6,#7,#226 for #203; #212,#226,#192 for #205; #203,#205,#212 for
   #226. Coordinates are clipped as homogeneous integers, keeping every
   polygon meeting the radius disk. For the optional background guard,
   reject a polygon only if **all vertices** lie inside an open disk of
   radius 1-.0323 around the extra reference. Convexity and the two
   squares' inscribed disks make this exclusion independent of bearings.
   Every angular leaf must close. A depth limit without proof raises
   an error; no near-zero numerical solver status is used.

4. **The blind spot of counting labels.** Joint quartets select one,
   two, or three interior pivots in 2,548, 174 and 4 cases respectively.
   For any selected pivot its immediate vertical neighbors are retained
   and have exactly the same reference x. The pivot at <=.7001 motion
   remains between them in y. A vertical line through the reference x
   shifted at most .4938 toward the pivot crosses both neighbors strictly
   inside their width (.4938+.0061 < .5). To guarantee offset <=.2071
   from the pivot, shift by min(.4938, absolute pivot x displacement).
   Its offset is <=.2063. At this offset a unit square of any bearing has
   chord >=1 (parent proof). The ordered flanks therefore still cost
   two units of y separation, even if the pivot spins freely. The original
   blade contradiction survives. A nominal hit need not drop the load.

## Preregistration rule, not a launch

Stop the ordinary three-role repair. Only consider a genuinely paid
corner change if it first exhibits hard SAT, including wall, flank and
displaced-seat checks, and retains the required U floors on **both**
#6 and #7. For example, a <=.50 proposal requires #203 travel >.285
and #207 travel >.032; #207 is outside the registered 143 and must
actually be rehoused, not deleted. Do not rank the remaining 464 pairs
as if any were feasible.

If that independent corner gate is passed in future, group by upper
pair, not by triple. A possible bounded design is at most 16 previously
untested discovery pairs from the 432 not containing #204 and 4 withheld
transfer pairs from the 32 containing #204, with matched held-role
controls and identical evaluation budgets. Exclude all previously used
pairs before freezing the split; do not call a case held out if it
helped design the repair. Require physical count preservation and four
local evaluator paths before treating any narrower result as progress.
No such follow-on was run or shown viable here.
