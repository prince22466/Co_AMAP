# n257 | Rational turn with a five-unit diagonal phase reset

No offer. The two generated graphs each return **245** whole units at nominal side 16.530526. The bend adds 14 tilted units but costs exactly 14 upright positions. Even a continuous outer cover with all optional sites reselected caps this bend at **252**, below the required 257. No whole-box fit, target improvement or upload.

Run from Co_Kaggle/g9: `python -B -m autoresearch.temp8.dotty_1.astra63_bend257.run`. One CPU thread, roughly 22 CPU seconds. Source hash and local v20 evaluator pinned. The n257 positive source is read only for a separate calibration; its 85 oblique and 172 axial labels do not enter either generator. The receipt and three assembly files are local controls.

## Construct the handoff first

Use r=x+y, s=x−y, centered about the square, and a sign a for a rational bearing ±atan(3/4). A face-connected local lattice has steps e=(1.4,.2a) and v=(.2a,−1.4) in (r,s). The key cancellation is **7e+a v=(10,0)**, exactly (5,5) in (x,y). So a small off-center tooth can reset its wall phase five integer rows later, avoiding a long continuous rectangular slab.

A cross-sign unit pair is separated if max(7|Δr|+|Δs|, |Δr|+7|Δs|) ≥ 11.2. Indeed the alignment cosines between their normals have magnitudes .28 and .96, giving support .5+.5(.28+.96)=1.12. For equal signs the test is max(|7Δr+aΔs|,|7Δs−aΔr|) ≥ 10. Consequently at nominal tangential slip Δs=.7 the bent junction uses Δr=1.5, the straight comparator Δr=93/70. These contacts are real; using the shorter same-sign separation across the bend would produce an overlap.

For lower and upper arms z=−1,+1 use signs (+,−) in the bend and (+,+) in the control. The nominal apex of each is (z Δr/2,−1.4+.35z). Both graphs require per arm:

* A 3×3 local tooth (i=z times 0,1,2; j=0,−1,−2).
* A single-file connector (i=z times 3,4,5,6; j=min(0,az)).
* A 2×2 reset tooth (i=z times 7,8; j=az,az−1).

The position is apex + i e + j v. This gives 34 compulsory seats linked through an actual registered cross-sign contact or the matched same-sign contact. Optional teeth use the same local lattices with |i|≤16, |j|≤12, and nominal z r≥−2, |s|≤7, |r|+|s|≤17. These last cuts define the finite stamp menu **before** continuous shifts. All optional teeth may be selected or dropped jointly.

Generate 296 upright alternatives separately from the four wall corners: (sx(A−i),sy(A−j)), A=(16.530526−1)/2, i,j≥0 integer and i+j≤14 at SE/NW or ≤6 at NE/SW. These overlap each other and the tilted regions; do not sum nominal counts. Choose a compatible subset after including the compulsory sockets.

## Fixed physical payment

At (r,s) translation (+.5,−.5) and Δs=.7 the wall and anchor tests leave 407 sites in the bend, 414 in the straight graph. Integer nonoverlap edges charge **every** overlap among the remaining alternatives. The stored bit masks encode two complete independent sets discovered via binary seat selection (`pick`), not pose files. The replay checks every selected site, anchor, wall and pair and proves matching upper bounds by weighted clique covers. Thus each is an exact fixed-graph maximum, not merely a solver status. Other registrations are handled below, not assumed equal.

| Fixed case | Tilt lower / upper | Axial SE / NW / NE / SW | Total | Exact upper on this graph |
|---|---:|---:|---:|---:|
| Bend | 38 / 23 | 86 / 82 / 7 / 9 | 245 | 245 |
| Straight | 24 / 23 | 94 / 87 / 7 / 10 | 245 | 245 |

There is an independent row budget that does **not** assume the corner grid for the returning upright centers. Hold only the actual selected oblique stamps. Take 16 probes x=j−7.5+δ_j, j=0…15 with nonincreasing δ_j in [−.23,.23] (steps .01). Each end gap to a wall is <1 at width 16.535540, and successive spacings are ≤1, so every unit upright can be assigned a probe. Unit-length intervals charged on each probe cannot overlap in their interiors or use open tilted chords, even for an endpoint assignment. Sum the integer floors of the free gaps. A finite minimum-cost recurrence picks the phase sequence, and transpose gives the other axis. All chord endpoints use the rational normal equations with a common denominator 24K (K=35,000,000).

* Bent: x/y probe caps 184/185. Thus **184** upright is already tight even with centers unrestricted for this tilted footprint.
* Straight: 199/200 for the 47 selected tilts, hence at most **246 total** with any upright return positions.

## Continuous envelope and scope

Also let the entire junction translate continuously by (p,q)∈[−1,1]² in (r,s), and let β∈[−.35,.35]. Move each arm additionally by z(−β/7,β). Then Δs=.7+2β ranges from 0 to 1.4 and the supporting equation 7Δr+Δs is constant (11.2 or 10). All upright alternatives can move independently by ±.026 per world coordinate, bearings fixed. This includes moving each nominal corner-anchor phase to a box of width 16.48. The outer wall is 16.535540, **above** both the requested 16.530533905932784 and original 16.535533905932784. A smaller box embeds in this one without relaxing the cap.

Each parameter cell is represented in scaled integers. A site is discarded only if necessarily outside a wall or in unavoidable conflict with a compulsory seat. On tilted pairs common translation cancels, leaving only the relative slide errors. For mixed pairs, use the upright support |Δr|+|Δs|<2.4 and both tilted inequalities |7Δr+aΔs|, |7Δs−aΔr|<12 for strict collision. Add the maximum possible coordinate errors to the left sides before declaring an edge. A ±.026 upright displacement costs at most .052 in |Δr|+|Δs| and 14×.026 in either oblique inequality. Ignoring distant edges and upright wall failures only enlarges the relaxation.

A guaranteed-conflict clique holds at most one unit. Greedy partitions are checked for exact membership and coverage. If needed, a fractional covering LP proposes weights for cliques; the program then verifies clique edges, scales and rounds up weights, adds any coverage deficits as singleton weights, and checks every vertex at integer coverage ≥1,000,000. The floor of total integer weight divided by 1,000,000 bounds the entire cell. The floating solver cannot establish a cap by itself. Subdivision covers both closed halves of every split; both arms use the same stopping rule (≤252, or ≤254 at depth ≥14). No unresolved leaves.

* Bent: 868 counted cells and 26 empty cells, cap **252**.
* Straight: 1,487 counted cells and 34 empty cells, cap **254**.

Neither of these upper bounds is a claim of attainment or a ranking of the schemes. They do not address other bearings, an unregistered replacement for a compulsory bridge, or inventories outside the stated menu. **16.48 is not credible on this register**: even at the enlarged width the bend needs at least five more units than its cap. Recovery needs a different geometry, not finer phase tuning here.

All-pairs and walls checked before and after a 1.0000002 expansion of centers only plus a .000001 inset in lower-left coordinates. All three saved controls pass the decimal, Python, pandas default and pandas round-trip v20 paths. Both generated controls reparse at side 16.5305291061052 (29,890 pairs each). The separately padded calibration remains above the target. Capacity statements refer to nominal placements and the stated continuous domains, not contact preservation after serialization padding.

