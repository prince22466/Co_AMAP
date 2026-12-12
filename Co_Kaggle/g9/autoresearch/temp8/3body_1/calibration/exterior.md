# How many squares have to move before reinsertion can help?

For the S5 historical recovery benchmark, keep a subset of the donor rigid,
allowing it arbitrary common rotation and translation, and remove or relocate
the rest. At the tightened recovery gate, a smaller framing square requires at
least **3 of 11**, **8 of 28**, and **17 of 106** squares to move independently.
The same minima hold at 25% and 50% of the way from S5 to the gate. The nine
remaining-subset witnesses pass all three pinned v20 parser routes at the
requested side. These are wall-fit results only: they do not say that the
removed squares can fit back, or bound optimizers that move the entire donor
non-rigidly. Nothing changes in the submission.

For a fixed bearing, the frame's left and bottom edges can slide to tile edge
events without losing any already-contained tile. Search those event pairs
exactly in floating point. For an angular interval with half-width d, any
subset contained at an in-interval bearing fits at the midpoint in a box of
side L × (cos d + sin d), up to a conservative numerical guard. Refine only
intervals that can exceed the current lower witness. All nine count brackets
closed. The tests include a grid crop and a three-square row whose exact fit can
be missed by angle samples without the expansion.

Run from the existing calibration environment (same module paths as blocks.py):

    python calibration/exterior.py s5.csv calibration/gate_receipt.json calibration/exterior_receipt.json

Implication: on these donors, spending more time testing one- or two-square
reinsertion into a rigid exterior cannot reach even a quarter of the benchmark
gap. A full-size continuation method is not ruled out.
