# R30 overlapping B69/C24: exact word and circuit audit

Two passes, one disjoint and one with overlapping six-group blocks, reached
**E2 0.105445886 Ha**, 5.85% lower than R29. The locked-word
overlap control was 0.108584503 Ha. Two-body error still exceeds **0.020 Ha**.
The unchanged one-body word kernel gives **E1 0.019371688 Ha**, a pass.
As all 2,277 two-body rows and coefficients were held during one-body polishing,
this is the actual chemistry of the same candidate, not a combination of arms.

The J5 ANGLE lookup used **11,148 T/pass**,
**29,551 total T**, peak ANGLE **Q122**, and
**Q409** scored. It passed **491,520**
isolated dirty/padded XOR and undo checks. A same-word block-local orthogonal
rotation leaves all words, chemical Gram/contraction and gap unchanged,
and reduces the exact arithmetic bill to **672.811028M**,
**4.987432× pre-rejection**, with
**2.72%** under the current cost rung.
Physical effective normalization is 55.666973668 with native
gap 4.720459996 Ha. No complete verification was attempted after the
two-body failure and there is no new accepted score.

The fixed union floor is **0.031076144 Ha**, and the independent group
cut binds **0.049030598 Ha** before rank caps. Keeping the same rows and
only refitting coefficients cannot pass. These are numerical bounds at
the exact tested geometry, not globally for the shape.

[Exact lookup](lookup.json) · [One-body short trace and audit](polish.json) ·
[Frozen two-body and circuit hashes](invariants.json) ·
[Lossless channel rotation](rotation.json) · [Cross-checked gate card](decision.json) ·
[Four-cut witness](multicut.json).

Use the [overlap profile and normalized input](../../profile/README.md)
and [physical qualification driver](../qualify_profile.sh) to reproduce.
