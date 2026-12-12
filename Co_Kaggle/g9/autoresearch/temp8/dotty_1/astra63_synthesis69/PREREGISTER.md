# n69 mixed-contact synthesis: protocol before generating seats

Pinned widths S13 n68 8.798795237218288; n69 8.827194655729746,
material 8.822194655729746. Use no incumbent center or angle as a seed.
n68 has 32 substantial tilts near -26 degrees, two small and 34 straight.
n69 has 18 substantial near +29 degrees, a 6 and 7 staircase, and two
caps. Aim for 25 substantial tilts with 44 straight. A homogeneous tilted
strip is not promising: the independent capacity lane reports low
single-angle capacities, so admit different choices at every placement.

Nominal W=8.822188. With i,j nonnegative integers use opposite posts
(.5+i,W-.5-j), (W-.5-i,.5+j) for i in [0,row[j]). Straight row lengths
6,5,4,3,2,1. Stagger lengths 7,6,5,2,1,0. Both include the additional
caps (.5,.5) and (W-.5,W-.5). Thus three end posts of each staircase
move to the other shoulder, not out of the box. Both arms have the
same count and budget; the stagger creates two opposite-end offsets
and a broader connective landing. No post is subsequently dropped.

Menu per new seat: atan(1/2),30 degrees,atan(3/4),41 degrees,
45 degrees, and the reflections of the first four, all independent.
Generate in increasing x+y order from legal contact events between
finite walls and the boundaries of true square exclusion polygons,
including vertices and the previous x+y support. Keep actual full
unit squares only. Bounded frontier beam, 384 states per stage, prefer
the earlier front, diversify by coarse pose. Same deterministic rule,
one pass per arm. C++ work ceiling 40 process CPU seconds per arm;
no repeated starts, no general packing optimizer, total budget 120 s.

Stop a branch when no next legal placement remains; stop either arm at
25 paid teeth or frontier exhaustion/time. Report exactly audited hard
count at material width. At 24 teeth, require a true SAT-compatible
additional unit before escalating. Do not fit missing units, treat an
empty marker as a seat, or turn a beam miss into an impossibility claim.
Use the same tiny dilation of centers (not squares) for both rescored
physical layouts. Check all pairs, walls and four pinned v20 routes.
No publication or source edits outside the assigned local folder.

