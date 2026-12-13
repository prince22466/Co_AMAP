# n90: independent gear ownership census

This is a finite combinatorial screen on a 10×10 board with one vacancy per row and column, restricted to centrally symmetric vacancy permutations. It reads no contestant layout. Replay with `node check.js` and compare against `receipt.json` (insignificant JSON whitespace is irrelevant).

At a crossing both diagonal neighbors have row and column vacancies in the directions toward the other neighbor. For each of the two endpoints as owner, test each component of the displacement as the lever direction. The two open propagation segments from the owner exclude their terminal holes; the third segment starts at the lever and runs toward its own vacancy. The first recursion rejects a pair of options if either moved set contains either endpoint of the other crossing. A second recursion would also preserve the other lever's support, but no assignment survives the first one.

- 3,840 vacancy permutations (5! × 2⁵).
- 1,550 have at least one immediate gear option at every crossing.
- 0 have compatible owners and opposite seats across all crossings (5,070 recursion nodes).
- For vacancy order (1,3,5,7,9,0,2,4,6,8), forced owners at (5,3) and (4,6), zero-based, lie on one another's lever tails.

This does not rule out jointly moved gears, another movement grammar, or asymmetric vacancies. No layout or score claim. Construction63 generated the census; 3body_1 independently replayed the source and confirmed the counts.
