# Growing a square packing at mixed-angle contacts

**No offer.** The contact mechanism reproduces the five-square mixed-angle control, but every actual n=190 arm in side 13.992 falls short even of the 182 squares already present in Submission 13 (pinned-v20 side 13.9709164362). We stopped rather than widening this growth search.

| From-scratch growth arm | Best count over four matched priorities | Bearing counts in that arm |
|---|---:|---|
| Axis-only, initially empty | 169 | 169 axis |
| Four bearings available, initially empty | 169 | 169 axis, no other bearing used |
| Same empty starts, restricted to outputs that actually used ≥2 bearings | 156 | 82 axis, 2 at 45°, 42 at +atan(1/7), 30 at −atan(1/7). 172 mixed near-contact pairs. |
| Four bearings, central analytic five-tile nucleus | 165 | 164 axis, one 45° central diamond; only four mixed near-contact pairs, all supplied by the initial motif. |

The initially empty 156-tile packing used contact across genuinely different local orientations; more locally plausible contacts did not create higher overall density. The other genuinely mixed empty arm had 291 mixed near-contact pairs but just 148 tiles. The 165-tile construct is the highest count having two bearings **if the supplied nucleus is included**. This distinction prevents a single inherited diamond from masquerading as evidence of new mixed-angle growth.

**Placement method.** For each prescribed incoming bearing, form a convex *center exclusion polygon* around each existing tile by adding the two centrally symmetric square shapes (Minkowski sum). Candidate centers come from intersections of two polygon boundaries, intersections with container walls, polygon vertices, and allowable box corners. When a tile is inserted, delete newly blocked candidates and generate new candidates involving its boundary. Thus centers are not selected from a prebuilt lattice, a fixed seam, or a harvested prior layout. Tiles are very slightly padded so nominal contacts have positive parser-safe clearance. Counts of mixed contacts in the table use a 2e−6 tolerance for the padded geometry, not an assertion of exact mathematical tangency. Four fixed insertion priorities trade off current contacts, lengths of parallel contacts, proximity and location; the search is greedy and never moves previously inserted tiles. Exhausting its candidates is not a packing impossibility result. atan(1/7)≈8.1301° is a fixed one-in-seven slope, not a searched range of angles.

**Positive control.** The four wall-corner axis squares are given. The 45° bearing is offered but the fifth center is not: the first new center is discovered between the corner tiles from the center exclusion geometry. All three pinned v20 parsers accept side 2.7071082812. Frozen control coordinates, their three parser outputs, and one diagnostic recording all 12 actual arms are included. No nonwinning actual layout is presented as an offer.

**Replay.** Compile in this directory; this geometric run needs only standard C++17. For three-parser checks add the existing project's refit module, pinned metric package and their dependencies to PYTHONPATH as in earlier Temp8 diagnostics.

    g++ -std=c++17 -O3 -Wall -Wextra contact.cpp -o contact
    ./contact pocket recovered
    cmp recovered.csv pocket_control.csv
    ./contact run mixed 0 1
    python validate.py recovered.csv mixed.csv

The mixed replay prints count 156, bearing counts 82/2/42/30 and 172 mixed near-contact pairs. To replay all 12 receipts, take every priority 0,1,2,3 (first numeric argument) and seed class 0,1,2 (second).
