# A fractional-position test passes exactly; every physical lift misses 17

**Scoped result:** In a square of side 4.69, the best possible result across the 16 selected two-tilt residue patterns is **exactly 16 unit squares**, not 17. The remaining squares may be translated arbitrarily, but must be upright. This is not a general upper bound on the 17-square problem. The legal 16-square witness has actual width 4.652345751020409, worse than its own 4×4 grid. The known n17 benchmark is about 4.67553; even 17 at 4.69 would be diagnostic, not automatically a score gain.

![Phase regions and the 16-square physical witness](phase_lift.svg)

## 1. Inverse design in measuring-phase space

For a box of side k+δ with 0<δ<1, translate an integer grid by a phase (u,v) in U=(δ,1)². It then places exactly k² marker points inside the box. At generic phases every upright unit square covers exactly one marker. The signed deficit of a tilted tile is **1 minus its number of markers**; two markers mean a *negative* contribution. Disjoint interiors can cover at most k² markers, so fitting k²+1 tiles requires aggregate signed deficit at least one throughout generic U. The tilts' fractional center coordinates matter here; their integer translations do not. This is a necessary measuring test, not a periodic physical packing.

A single tilted square giving deficit one must avoid U+Z² with its entire interior. The greatest torus distance to that set is δ/√2: each Cartesian coordinate is at most δ/2 from the corresponding safe marker coordinate interval, and both maxima can occur together. The unit square contains an open disk of radius 1/2, so any bearing fails for δ<1/√2. At equality the central 45° diamond tangent to those obstacles works generically. A five-tile true physical control (four upright corners and one central 45° tile at wall side 2.72) passes pinned v20; this control is not a new n5 result.

At δ=13/20, a 17×17 probe grid screened 6,144 individual kernels (6 rational bearings × 32² residues), 242 eligible singles, and 342 possible signed pairs. Probe hits are not proofs. Sixteen diverse candidate pairs were ranked and retained whose **full exact rational phase arrangements** pass. We did not prove the status of the other pairs. As U for the physical δ=.69 is a subset of U at .65, all selected pairs also pass the necessary test at 4.69. Generic phases exclude a finite set of cell edges; equivalently the inequality applies to every positive-area chamber. No feasibility inference relies on assigning a boundary marker twice.

Example: fractional centers (10/32,7/32), (10/32,13/32), directions (21/29,+20/29), (21/29,−20/29). Thirteen chambers have occupancies (0,0), (0,1), or (1,0) and tile the entire phase area 49/400. Each therefore has signed deficit one or two. Minimum of two tilted squares for this **marker-only** criterion is exact. A third, adversarial tile preserves the union of all marker holes but produces double hits; two positive-area regions have deficit zero. Counting holes without subtracting doubles would falsely accept it.

## 2. The finite physical lift and tight count

At side 469/100, enumerate every wall-admissible integer translation of each of the two frozen poses: 9×9 per pattern, 1,296 in total. Exact separating-axis checks discard **528 overlapping** pairs. Each of the **768 nonoverlapping** remaining pairs has a rational stabbing-line certificate: choose four vertical (or horizontal) lines one unit apart with first coordinate in (.69,1). Every upright unit crosses such a line at a generic phase. Each consumes an interval of length one; the tilted pair splits each line into free components. The sum of the floor of each component's length bounds the total upright count, with unrestricted centers. The first sufficient bounds found are 14 upright in 648 cases, 13 in 114, and 12 in six. These individual bounds need not be tight. None allows the required 15. No integer lifts were skipped or timed out.

To avoid an upright edge exactly coinciding with a stabbing line, the certificate phase can move by any sufficiently small generic offset: the smallest distance to a wall or tilted-vertex event is 13/5000, smallest upward distance of any free length to its next integer is 533/42000, and individual chord endpoints have absolute slope at most 21/20. A common absolute perturbation below **13/10000** can therefore avoid all finitely many upright-edge events of a hypothetical packing without raising any certified upper bound. These are exact rational checks, not float tolerances.

An independent upright-column dynamic program found a matching **14 upright + 2 tilted** witness. The exact geometric realization using the specified rational directions and decimal upright centers has at least 3/5000000 wall margin and 3/10000000 signed pair gap. The emitted angle strings also pass all three metric transports. A proof with rational directions and a separately replayed physical CSV matter because the former does not assume an angle parser is exact. The n16 CSV SHA-256 is `edd2b7a4732c3cc5255724da5c21cb7b1adb426191a3271b138731db4cf31ff9`.

## Replay

From the G9 scratch workspace with its pinned v20 verifier, NumPy/pandas, and original solver helpers:

```sh
sh research_astra_solver/phasetorus/run.sh research_astra_solver/phasetorus/replay local_replay
```

- `freeze.json`: method and gates. `synth.py`, `synth.json`, `partition.json`: finite screening, all retained exact signed arrangements, adversarial control and complete example cells.
- `lift.py`, `lifts.json`, `positive_5.csv`, `positive.json`: all integer lifts with individual collision/cut receipts and the n5 control.
- `lower.py`, `lower.csv`, `lower.json`: true n16 lower witness and three transports.
- `check.py`, `checks.json`: independently rederive signed areas for every retained pattern and decoy by vertical stripe decomposition, enumerate admissible lifts, use corner projections and halfspace chord intervals, verify perturbation and physical margins, and call pinned v20 on both output CSVs. No incumbent poses are read by any of these scripts.
- `diagram.py`, `phase_lift.svg`, `run.sh`: figure and full replay. No production construction or Kaggle upload.
