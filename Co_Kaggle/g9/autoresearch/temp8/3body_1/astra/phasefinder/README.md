# Event-driven phase selection for exact refill certificates

For a fixed set of valid, nonoverlapping convex obstacles in a square, a horizontal generic scanline's remaining interval lengths bound how many horizontal unit chords a proposed all-upright refill could put on that line. Sum the integer capacities over unit-spaced parallel lines to get a necessary bound. Repeat on the other axis. Different phases can give different bounds; a centered scanline alone can mislead.

`phasefinder.py` selects good phases without rerunning a geometric search. It divides the transverse coordinate at all obstacle vertices. Between vertices each active endpoint is affine; because valid obstacle interiors are disjoint, their order does not change except at events. It splits also when a numerically inward-shrunk chord disappears and whenever a free gap crosses an integer width. Mapping the transverse events modulo one gives the phase sweep. A midpoint of a wide minimizing interval is a useful candidate for a separate, outward-rounded interval certificate.

**This binary64 code is only a phase scout.** It uses a 1e-10 inward chord guard and merges events within 1e-12; it is not proof of capacity at a sampled phase or of phase completeness. Inputs must be convex, fit the square, and not overlap in their interiors. Never infer feasibility from the scout, and do not use it to truncate legitimate nonupright tiles. Recheck a chosen phase with validated interval geometry like `pair292/proof.py` or `mixedpins282/residual.py`.

## Historical fixtures only

- Fixed n291 panels + two retired diagonal additions: in each direction the numerical scan gives cap 238 on about 58.8466% of the 17-line phase interval and cap 240 otherwise. Keeping the 234 untouched uprights too, the sharp cap 2 is visible on only about 3.1068% (midpoints approximately .72862 and .85638). The original separate exact checks at .600 for 238 and .730 for 2 already reject this layout; the sweep explains the centered false positive.
- Fixed n273 grain alone and with the nine historical tilts: numerical 16-line minima are the original 152 and 134, respectively, in both axes across the whole resolved 16-line interval.

Test from this folder:

    python test_fixtures.py /path/to/s13.csv /path/to/s6.csv | cmp - receipt.json

No new packing, phase-derived production placement, score change or reopened research lane.

Root additionally replayed all eight n292 event-selected witnesses (.6460533905, .9389466095, .7286165235, .8563834765 in H and V) using the existing interval proof, and got the expected 238 or 2 respectively.
