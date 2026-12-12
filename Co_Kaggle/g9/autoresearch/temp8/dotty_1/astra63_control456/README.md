# n456: numerical control for the four-support holdout

This independently reproduces the Temp 8 coordinator's deletion control
from our pinned own Submission 13. It is not a packing, a search over
new positions for the deleted squares, or a lower bound for arbitrary
physical layouts. The model fixes all other separating axes to the
direction of largest initial SAT gap, a restriction on physical moves.
Omitting every row and wall inequality incident to selected squares
optimistically relaxes the restricted model.

The centered bounding box and independent ±.05 XY windows, fixed
angles, pair distance ≤1.7 and original clearance <.2 leave 1,588
pair constraints. HiGHS dual/primal tolerance is 1e-10. Of 70
four-of-eight selections none of the six hitting two of the stated
support families nor the 48 hitting three changes width to 1e-8.
All 16 hitting four gain between .002593006421 and .003442928770
numerically. Removing all 14 same-bearing units produces the same
best bound 21.843224264073676. These widths are not physical candidates.
There is not enough margin for a .005 improvement *in the restricted
fixed-face control* even after deleting all 14.

The two marked first choices remove [149,165,434,440] from four
families and [135,149,440,445] from two. They are fixed test choices,
not rankings learned on the continuous physical results. Keep the
physical screen independent and report unresolved as unresolved.

Run from Co_Kaggle/g9 under the pinned NumPy/SciPy stack:

    D=autoresearch/temp8/dotty_1/astra63_control456
    python -B -Wignore "$D/deletion.py" > /tmp/control456.json
    cmp "$D/deletion.json" /tmp/control456.json
