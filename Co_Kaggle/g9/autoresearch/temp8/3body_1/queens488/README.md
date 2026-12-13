# Four staggered rational cores leave at most 422 upright seats

Fix exactly 64 tilted units in [0,W]², W=22+4/7. **At most 486 total**
when every other unit is upright. This is not a packing of 486, a claim
for re-registered or rotated cores, or a score improvement.

Take the analytical 16-tooth pattern from cross123 (bearing and register
informed by tooth171). Put L=7+4/7. The eight explicit (u,v) pairs in
check.py map to (L−(4u−3v)/5,(3u+4v)/5); add their reflections in
the box center (L/2,L/2). Translate this group by (0,5),(5,15),
(10,0),(15,10) without changing the bearing. All 2,016 pair tests
on common axes (−4,3)/5 and (3,4)/5 and all 256 wall tests pass.

Draw vertical lines x=i+3/5 for i=0,…,21, precisely all such lines
inside the box. Charge an upright with lower-left (a,b) to the unique
line in [a,a+1). Its open height interval (b,b+1) must avoid every
tilted **interior** on that line. Even at x=a, an intersection persists
slightly to the right by openness. For the same reason two uprights
charged to one line cannot have overlapping height interiors. Thus
each gap of length g along the line holds at most floor(g) charges.
Touching endpoints are allowed. Coalescing adjacent sections loses
only an isolated point, which cannot hold a positive-length interval.

For a fixed tilt with center (X,Y), solve |−4(x−X)+3(y−Y)|<5/2
and |3(x−X)+4(y−Y)|<5/2 for y. Union these sections, including
the two exterior gaps against y=0 and y=W when computing capacities.
The exact floors sum by line to

    22 20 18 19 18 20 19 18 19 18 20 20 18 19 18 20 19 18 19 18 20 22

At x=6.6 and 16.6 the gap between cores is 39/4, containing at most
nine rather than ten uprights. The reversed ordering at x=11.6
still allows 20 charges in its line bound. Total 422, two short
of 424. No layouts read, optimizer, or submission.

Replay: `sha256sum -c checksums.txt && python3 -B check.py | cmp - receipt.json`.
