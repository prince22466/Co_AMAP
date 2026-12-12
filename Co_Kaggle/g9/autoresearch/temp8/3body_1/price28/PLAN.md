# n28 count columns using shared marker prices
Registered on main 934480f78f17fe9d3293f69fcb6105a62c8ccbf4 and clarified ff911f91a6ad27503f8fb98d4cebb5b3ec29ee11.
Local only. No donor files, target layouts, coordinate imports, or nonlinear polishing.
S13 scalar from calibration/gate_receipt.json (SHA c17e2cfa2c8f112bacc7eb63dd47894283b09cf595e96e08c1a36a3982892330):
5.824444616674064. Only a certified 28 at no more than 5.812 (all three v20 parses) meets the production gate.

Before production, require (1) four-to-five synthetic blocked-corner recovery by whole integer
selection and (2) analytical 27 accepted on all three parses. For (1), the three upright corners except
SW, plus a blocker centered at (1.2,1.2), in W=2.72. One point per resident at center+(.46,-.46).
All wall corners + center, all point incidence-crossing vertices and wall intersections for 0°/45°,
plus originals in the fixture master. Missing SW and diamond center must each have zero price and
conflict with blocker, not with one another or other originals. Fixture only: 1 LP, 1 integer solve each
2 seconds; branch cap 1024. For (2), B=5.81199, p=1.0000002; four 5×5 corner grids and two 5-square
45° diagonals through the center (109 unique offers). Lower witness uses two 10-square NW/SE banks
(indices i+j≤3 in their own grids), SW/NE caps and main diagonal. No witness columns locked.

Every production event in both arms is one true square in the same box. Clearance padding 1e-7
at walls (at least); pair deficits under 2e-9 join the conflict graph. Duplicate x,y,bearing
keys at 1e-9 removed. Strict stabbing test uses unit half-width less 2e-11. Initial integer
control on the common menu, then up to six paired rounds, stopping after the first certified
target or on cap. 1 + 12 production binary cardinality solves capped at 4s and 1024 nodes;
12 minimum point-cover price LPs at 2s each. One CPU thread, 120 process CPU seconds aggregate
including controls and v20 checks. Price LP needs solver success, feasible primal and dual,
checked gap; otherwise stop. Capped count retains the last legal result unless a stronger checked
integer selection is returned. Never claim a global bound or one from a timeout.

Common 11² marker grid (.339+.5i,.372+.5j) plus union of ≤24 distinct pair midpoints per arm,
requiring both interiors, preferring mixed bearings and high SAT penetration. Only used marker rows
are charged. For each offered unit, the sum of its strict interior prices must be at least one.
Treatment minimizes sum of nonnegative point prices. Control allocates price one per offer equally
among its own markers and sums by point. Both scores computed in each arm. Candidate pool recomputed
from the shared marker union each round, no master-history constraints other than preventing duplicates.
Bearings 0°, ±atan(1/4), ±atan(1/2), ±atan(3/4), 45°. Intersections of point projections ±.5
in tile frame, their intersections with inset center walls, wall corners and box center. This finite
floating-point event list is a heuristic, not certified continuum pricing.

Per arm and bearing, admit at most six distinct sites spaced ≥.18 in-batch, ranking by assigned
price rounded to 1e-9, then decreasing rounded Euclidean distance to nearest prior offer center,
then rounded x,y and stable event index. Same tie rule for zero and higher prices; prices ≥1 allowed
after lower ranks. Same number per arm chosen; each master ≤397 sites. Check proposed prices
against point ownership. For binary upper rows, use common-marker cliques and every remaining
SAT conflict; optimize whole selected count, without an LP cleanup or room expansion.
