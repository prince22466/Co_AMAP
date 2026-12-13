# n242: complementary sliding grains above a staggered 225-seat substrate

At W=15.995 a **three-rung, six-square interlock** is real and pays more than it displaces. However, the two-handed version reaches **234** and the one-handed control **235**. These are exact counts for the respective finite menus, not overall records. The mixed arm misses the target by eight. No fitter, no scoring candidate. Owned n241 side 15.987117095150254 is a held-out scalar only. The generator does not read submission coordinates.

## Reproduce

From temp8 run `python -B -m autoresearch.temp8.dotty_1.astra63_three242.run`. SHA-256 of receipt.json here: `17c78d770d4c936ee7bd9b109e0d01f9a4d4dda9be453ff71215ac8b911d7633`. One local worker, seed 0 by convention, no stochastic starts. Replay measured 12.79 process seconds and 155916 KiB peak RSS. The same selection, clique-price and exact-host extension budgets apply to each arm; these are finite graphs, not time-limited fits. Wall/phase choices are informed by exploratory register comparisons; the two-arm outcome is descriptive, not a held-out statistical effect.

Five separate hard CSVs pass all pairs and walls, decimal, Python, pandas default and pandas round-trip through pinned v20. Use C=15.994990 internally and scale only centers by 1.0000002, then shift both coordinates by +1e-6 to leave strict gaps. The two comparisons and both 225-host witnesses have side 15.994992998998. The 234 has 27,261 tested pairs and the 235 has 27,495. Minimum pair margin of all five exceeds 1.99e-7; wall margin exceeds 1.09e-6. No side of an individual square changes.

## Generate the geometry before choosing occupants

The 225 nominal upright addresses are (i,j) with i,j=0,…,14. Every address has four candidate centers (i+.5+u,j+.5+v), with u,v chosen independently from {0,C−15}. At most one of the four mutually conflicting alternatives can be selected. All other axial conflicts are checked too. This allows different rows, columns and individual addresses to choose different wall phases; no dividing line is imposed. The same bank-choice code also runs a cold two-lattice calibration: at D=8+11/√2, offer centered 45° centers D/2+(i+j,i−j)/√2, −5≤i,j≤5, and all 900 axial options. With no forced seats it returns 121 diamonds and 112 uprights and an integer upper of 233. The triangular corner construction gives 28 uprights per corner and is independently evident from the four rank-7 stairs. This is a pipeline calibration, not a new n233 experiment.

For c²+s²=1 use (c,s)=(24,7)/25, β=atan(s/c), κ=c²−s². In centered coordinates define d=1/(2c), D=c+s−sd/c, and let j,k be integers. Two opposed series of candidates have signed bearings +β and −β:

    L(j,k) = (−D/2−c(j+u_k), −d/2+k/c−s(j+u_k))
    R(j,k) = ( D/2+c(j+v_k),  d/2+k/c−s(j+v_k))

Adjacent j differ by one unit along the relevant face. An arbitrary longitudinal slide of a complete row preserves the normal pitch between parallel ranks. For the two j=0 seats at rank k to meet on normal (c,s), their projection needs to equal c(c+s), so u_k+κv_k=0. For L(0,k) to meet R(0,k−1) on (c,−s), the requirement is κu_k+v_(k−1)=0. Thus

    v_(k−1)=κ²v_k,     u_k=−κv_k.

These relations select contacts, not feasibility. The nominal transverse separation d is half one vertical pitch, so the two neighboring candidate pairs can both touch. Start the backward recurrence at k=2, with v_k=A κ^(2 max(0,2−k)). At k>2 hold phase constant and do not assume further cross-contacts. Set τ to the fractional part of (C/2−(c+s)+s/(4c²))/c. A=−τ/κ aligns the left outer column with the wall, A=τ aligns the right, and A=0 is the straight register. Enumerate j,k from −21 through 21 with wall clipping. The primary coupling uses the left-wall register.

Force exactly the six j=0 seats for k=−1,0,1. Actual four-normal SAT confirms five opposite-hand tangencies (three across a rung and two staggered), with all four other opposite-hand pairs strictly clear. Add both grains over the entire box, not just their nominal sides. There are 1,097 positive-negative conflicts before conditioning on those seats. Ten accepted positive squares have centers right of the midline, as do all six negative squares. The one-hand matched control uses the same three L(0,k) plus L(−1,k) in lieu of their R neighbors, and offers only positive returns. No actor is counted before cross-conflict resolution.

## Price the displaced roles

Select a stable set in the complete SAT graph using maximal-clique constraints. The cardinality relaxations for both displayed graphs return integral witnesses. **Then** extend each witness's surviving uprights to 225 compatible addresses, without moving any survivor. The secondary LP favors a consistent tiny wall-phase tie break and must return an actual integral host. Directly count which of these 225 conflict with each grain. Both actual extended hosts are saved.

| arm | + tilt | − tilt | upright cost + | cost − | charged to both | uprights left | hard total |
|---|---:|---:|---:|---:|---:|---:|---:|
| one-hand | 113 | 0 | 103 | 0 | 0 | 122 | 235 |
| linked | 93 | 6 | 87 | 6 | 3 | 135 | 234 |

The three shared victims in the displayed host have menu indices 111,112,338. The negative group alone just breaks even, but after the positive group has paid its victims, it adds six while displacing only three more. The net 225−(87+6−3)+99=234 is physical. Individual cost splits can vary with a different completion of the axial host. Neither one-way matching arithmetic nor the marker count alone establishes a gain.

## Scoped upper bounds

The solver proposes nonnegative clique prices. Round each up in millionths; check every positive clique is pairwise conflicting and every vertex is priced to at least 1,000,000. The sum divided by 1,000,000, floored, plus the number of mandatory units bounds the count. The proof uses the actual nominal SAT conflict graph (positive intersection threshold 1e-10), not LP convergence. The receipt includes integer masses and hashes. The exact primary graphs have 6 forced plus 228.000299 priced free capacity, or 6 plus 229.000114 for the control.

The broader check takes the union of **all three phase laws** for each sign, including same-sign conflicts among incompatible row variants. Each additional seat can independently choose any preset phase; all four upright options per marker remain available. No cut or symmetry is required. The two absolute slopes are checked separately, not mixed in one graph.

| absolute tangent | total nodes | cap with mandatory knot | cap without any mandatory seat |
|---|---:|---:|---:|
| 7/24 | 2,256 | 234 | 236 |
| 5/12 | 2,204 | 232 | 235 |

Consequently in the 7/24 family, even dropping the knot requires at least six additional off-menu roles for a 242, by deleting any such exceptions and applying the cap to the remainder. This is not a bound for unrestricted translations or rotations, nor is the 236 an attained count. The current two-grain payment has no 241-plus-seat precursor.

