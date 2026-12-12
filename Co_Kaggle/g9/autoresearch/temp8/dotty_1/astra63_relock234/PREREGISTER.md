# n234 two-step contact register (one thread, no restarts)

The only layout input is owned pinned S13 n234. Side to beat:
15.804554977481999; material side 15.799554977481999. No claim follows
from a changed wall or bottleneck. A wider n234 is diagnostic only.

Before solving the first move: choose the loaded cross-bearing contact
(>=15 degree relative angle) with largest sum of two width-LP reaction
loads divided by its alternative signed-face deficit, computed from S13.
Each reaction LP minimizes x or y with the other span capped at S13.
Require sum load >=1e-4; take the least deficit alternative penetrating
by (1e-6,.25], turning >=10 degrees. Choose exactly once, expected
#13->183. Freeze that one face transfer and force the old supporting
direction to fall short by >=.010. All angles fixed. All centers have
the same +/- .65 coordinate window around their S13 locations, all
unselected normals preserved, signed unit clearance target 4e-7.
Solve min square width, then min L1 movement to donor at width+5e-8.
Verify every pair/wall and all four pinned v20 routes before continuing.
No hard 234, no genuine transfer, or no new physical bottleneck: STOP.

Register the first newly tightened **loaded** pair or wall excluding the
direct transfer, motion bounds, and artificial old-face exclusion: S13
gap >1e-5, now physically <=2e-6 and width pressure >1e-6. First means
fewest hops on the loaded contact graph from the transfer, then greatest
load then index; no assertion of continuous-time chronology. Freeze the
physical seed and the new bottleneck before selecting stage two.

One additional discrete face change per treatment, selected once from
the same menu of tight signed supports at that frozen seed (same face
deficit and turn criteria as above, but allow all relative bearings and
all loads, excluding stage one). Rank the mechanical choice by connection
to the new lock and through-load to both opposing walls; trace x and y
components separately. Choose the competing move by smallest alternative
face deficit alone. Detail the path formula and both selected moves
before fitting either. If unavailable, or identical, do not hunt for a
friendlier comparison. Both get one min-width LP + the same displacement
tie-break toward the same frozen seed, the same .010 old-face deficit,
and keep the exact stage-one pivot. Include an unchanged second-stage
control. Record infeasibility as such, never as an optimality certificate.
No rotation, broad search, outside poses, publication or upload.

