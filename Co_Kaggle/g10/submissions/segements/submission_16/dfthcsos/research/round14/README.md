# Round 14: compact redesign and a separate full-scale check

The target remains 30× versus the unchanged S14 segment. The compact experiments below use the original molecular target and unchanged chemistry metric. Their lookup counts are exact, but their cost projections are not verifier scores.

* [Partial replacement limits](replacement/REPLACEMENT_BOUNDS.md): on the R13 compact fit, at least 22 of its 27 groups must change if all untouched group contributions stay fixed. Alternatively, the new geometry must add at least 240 independent packed-pair directions outside the old span, even after relaxing all coefficient constraints. These are local, incumbent-relative necessities, not global impossibility results.
* [Native six-bit geodesic updates](geometry/): change orbital rows along residual-guided paths, using exact circuit cost as a guard, with matched endpoint and frozen-geometry controls.
* [Matched C11 versus C12](rank/): test the rank/stack-resource trade on identical discrete proposals.
* [Full-size fourteenth-plane lane](full/FOURTEENTH_PLANE.md): marginal circuit refinement, distinct from work toward a compact submission.
