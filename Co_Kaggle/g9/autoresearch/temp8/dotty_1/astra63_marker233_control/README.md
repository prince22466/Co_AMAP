# n233: per-grid seat-credit control

Verified the Temp 8 coordinator's exact centered-register calculation with
rational squares, not geometric tolerances. An upright must consume one
interior marker from each 15×15 phase grid. A fixed diamond at integer
lattice indices owns its interior markers. Each phase has 225 markers.
A packing of 233 needs at least eight net credits `sum(1−hits)` from the
non-upright squares on **every** phase. Positive credit is not enough if
the square overlaps another or cannot enter the box.

At material width 15.773174593052038 the full nominal diamond lattice
gives only one credit in each of four restrictive phases, and eight in
the other four. Allow any subset contiguous in each lattice row but
retaining the central 7×7. The sum of row maxima is 60 over eight grids,
giving cap 225+floor(60/8)=232. Symmetry gives the corresponding result
for column-contiguous subsets. Exact fixed registration only; neither
whole-layout rotations, shifted core, nor off-grid mixed shells are
excluded. This does not claim that splitting two rows is sufficient.
At incumbent width the different valid phase menu gives eight per grid
on the full lattice, recovering the necessary gate, not a new layout.

From Co_Kaggle/g9:

    D=autoresearch/temp8/dotty_1/astra63_marker233_control
    python "$D/markers.py" > /tmp/marker233.json
    cmp "$D/marker_control.json" /tmp/marker233.json
