# n318: true rectangular envelopes of unchanged S13 modules

**Decisive for this representation, not a result for general n318.** Any
arrangement of unchanged S13 modules with disjoint axis-aligned rectangular
envelopes, plus loose upright units, holds at most **308 below 18** or
**307 at 17.9844**. Translation, reflections preserving the axes, quarter
turns, arbitrary non-guillotine positioning and repetitions are all allowed.
The bounds are attained by the individual owned n308 and n307 packings.
If envelopes can overlap without their unit tiles overlapping, if modules
are cut or deformed, or if they can rotate through non-right angles, the
certificate says nothing.

## Proof

Round the lower endpoint of each interval-enclosed width and height down to
integer units. This reduces the size of the enclosing rectangle, so can only
help packing. For a rectangle with quantized size `a × b` and `n` unit tiles,
assign re-embedding widths `A=ceil(10^7 sqrt(n a/b))` and
`B=ceil(10^7 sqrt(n b/a))`. The two assigned widths multiply to at least
`10^14 n`. Their integer computation uses integer division and integer
square roots with an explicit ceil test.

In one axis, make a directed edge from rectangle i to rectangle j if their
original intervals are ordered and disjoint, including endpoint contact.
Such a graph is acyclic. In any chain the original widths sum to at most
the container side, and rounded-down widths satisfy the corresponding
integer capacity. The 1D unbounded integer knapsack that allows **both**
package orientations (and drops the other axis constraint) gives an upper
bound U on the total new width of any chain. Place each new interval at
the longest preceding chain length: all original interval disjointness
relations remain. Repeat for the other axis. Any pair of rectangles that
originally did not overlap was separated in at least one axis and stays
separated, so total assigned area ≤ U². Thus tile count ≤ floor(U²/10^14).

At strict side <18 the capacity is `18*scale-1` rather than the capacity
of 18; the bound covers **all** strictly smaller sides. At 17.9844 use
floor(17.9844*scale). An individual module with n≥324 cannot fit by area.
All accepted S13 groups below that size were included, along with a loose
unit. The exact AABB lower endpoints use interval sin/cos and interval
min/max at 55 decimal digits on the pinned original CSV strings.

| Quantization | Strict <18 upper | ≤17.9844 upper |
|---:|---:|---:|
| 1/100 | 308 | 307 |
| 1/1000 | 308 | 307 |
| 1/10000 | 308 | 307 |

The separate square-box analysis uses the same theorem with reassigned
both-axis width `ceil(10^7 sqrt(n))`; it arrives at identical count bounds.
The vectorized knapsack and an independent scalar unbounded recurrence agree
at 1/100 and 1/1000, and a maximizing chain is reconstructed from each run.
Neither a maximizing 1D chain nor an upper bound is counted as a new layout.

## Replay

From the G9 directory, with Submission 13 and the verified baseline side
receipt in place:

```sh
OPENBLAS_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.n318_campaign.opaque_rectangles \
  submissions/submission_13.csv <baseline-scoring-output>/submission_details.csv
OPENBLAS_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.n318_campaign.opaque_modules \
  <baseline-scoring-output>/submission_details.csv
```

These checks do not change the pinned score or produce a Kaggle offer.

## Extension: arbitrary rigid module bearings

`opaque_rotations.py` removes the quarter-turn restriction on each module
independently. The bounding rectangles must still be **axis-aligned and
noninterleaving** in the final container. Freely rotating a loose unit
cannot help within this representation: its AABB contains an upright unit.

The extension takes corners inset by 4×10⁻⁸ and rounds them to interior
rational points, checking coordinate error with outward intervals. A
floating-point hull selects a subset only; selection errors could weaken
but not invalidate the span lower bound. Let each angular cell be bounded
by two rational unit rays parameterized by `t=k/den`,
`(cos θ,sin θ)=((1−t²)/(1+t²),2t/(1+t²))`. The point pair winning
at either endpoint can witness a span on the whole cell. Its projection
cannot drop below the smaller endpoint projection when both are positive
(cosine concavity on the positive half-cycle). Taking the better of these
bounds for each dimension gives conservative quantized width/height
pairs for all angles, not just for the tested rays. Both orientations are
included, covering the quadrant swap. All projection arithmetic on
the rational hull points is integer arithmetic with overflow guards.

Angle nets with 512 and 1,024 cells each independently gave **308 below
18 and 307 at 17.9844** at both width scales (1/100 and 1/1000).
Each result also passed the independent scalar knapsack recurrence.

```sh
OPENBLAS_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.n318_campaign.opaque_rotations \
  submissions/submission_13.csv <baseline-scoring-output>/submission_details.csv --den 1024
```
