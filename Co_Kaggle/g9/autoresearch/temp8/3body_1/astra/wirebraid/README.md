# n124: an exact obstruction before any placement search

**This specific finite four-direction braid family cannot beat the benchmark.** If k² upright tiles are all k×k orthogonal wire crossings in a finite rhombus tiling, any realization containing an extra unit square needs wall side at least **k+1/√2**, when the designation “upright” is parallel to the walls. For n124 with k=11, this is **11.7071067811865475…**, already **0.0502525316941575…** wider than the owned S13 at **11.65685424949239** (exact, default and round-trip v20). No numerical target search was run.

## Representation and scope

Take unit vectors U=(1,0), A=(c,s), W=(0,1), B=(−s,c) in this angular order. By a symmetry of the square and swapping the named oblique families as needed we may assume 0 < θ ≤ π/4, c=cos θ ≥ 1/√2, s=sin θ. Start a word consisting of copies of U then A then W then B. Make adjacent forward-to-reverse swaps between distinct letters until the angular order reverses. Each pair of differently directed wires crosses once. A swap with prefix-vector sum P and generators v,w creates the unit-edge parallelogram with corners P, P+v, P+v+w, P+w. This monotonically sweeps area between two boundary paths; exchanging one rising pair for the reverse adds the one tile on the other side of the current path. Equivalently, choose a vector t strictly positive on all four generators; all paths are graphs along t, with each replacement bulging to the same side, so face interiors do not overlap. The full host zonogon need not fit the tested box: the bound applies to the **true bounding box of the selected unit squares**.

Count k U wires, k W wires. Every U/W crossing is a true upright unit square. One A and three B wires produce three more true unit squares at A/B crossings for n124 (the reflected allocation is included). The other four pair types are nonright rhombi and are *not* counted. Any multiplicities of oblique wires, any valid braid word, and arbitrary relative θ are allowed in the obstruction below. At θ=0, all countable units are upright; k²+1 upright squares in a side <k+1 are impossible by generic translated unit-grid markers. We do not exclude an unequal k₁×k₂ upright grid, a whole-network rotation relative to walls, or unrelated nonnetwork packings.

## Span proof: rigid core without assuming fixed contacts

Label copies of each parallel letter by their original order. Since equal letters never swap, the U/W crossing for copies numbered i,j (starting at zero) has lower-left point

    (i + c a_ij − s b_ij,   j + s a_ij + c b_ij),

where a_ij,b_ij are the counts of A,B letters before that adjacent pair when swapped. The following monotonicities are a consequence of the words, not of assumed geometric contacts:

- For W_j, the U crossings happen in order i=k−1,…,0. A can cross W only by leaving its prefix; B can cross W only by entering it. Thus **as i increases, a does not decrease and b does not increase**.
- For U_i, W crossings happen in order j=0,…,k−1. A and B can both cross U only by entering its prefix. Thus **as j increases, both a and b do not decrease**.

In any box of side k+δ with 0≤δ<1/√2, the x-extent in row j is k+c(a_last−a_first)+s(b_first−b_last). Both corrections are nonnegative integers times the displayed coefficient. Since c>δ, a is constant along every row, say a=a_j. The y-extent in column i likewise forces b constant along each column, say b=b_i. Consequently the whole selected-core x- and y-extents are exactly

    X = k + s(b_0−b_last) + c(max_j a_j−min_j a_j),
    Y = k + s(a_last−a_0) + c(max_i b_i−min_i b_i).

The c terms force both ranges to vanish. The complete k×k array is one solid translated block; this conclusion does not assume the oblique wires never interact elsewhere or restrict their mutual swaps.

No additional full square of **any bearing** can coexist with that block inside side k+δ for δ<1. Set r=|cos α|+|sin α|≥1 for a hypothetical added square. Its half-projection on either wall axis is h=r/2. For any direction with unit normal n, its center can exceed the solid block's supporting exterior corner by at most ||n||₁(δ−h) in that direction, even after translating the block and the square optimally. Nonoverlapping rectangles require separation (allowing tangency) on a block-axis or a tile-axis normal. A block-axis separator requires δ−h≥h, so δ≥r≥1. A tile-axis separator has ||n||₁=r and requires r(δ−h)≥1/2, so δ≥(r+1/r)/2≥1 as well. This proves impossibility for every δ<1/√2; it does not claim the endpoint is achievable.

## Small mechanism check and replay

`check.py` exactly builds the elementary three-wire braid using (1,0), (3/5,4/5), (0,1). The two reduced words place the genuine unit square at different positions: lower-left (3/5,4/5) versus (0,0). The two slack rhombi are not counted. In either embedding, the three exact rational face areas sum to 12/5, interiors are independently disjoint by vertex projections, and the host extents are 8/5 by 9/5 (counted-square width just 1). This is a geometric control, not a purported score gain. The evaluator reads n124 rows to return only scalar metrics; the construction/proof uses none of the reference positions.

```sh
sh research_astra_solver/wirebraid/run.sh research_astra_solver/wirebraid/replay local_replay
```

Files: `freeze.json`, `check.py`, `checks.json`, `run.sh`, `README.md`. The real decimal δ satisfies exactly 2δ²<1, included as an exact rational difference in the receipt. No new placement, production offer, network write or Kaggle run.
