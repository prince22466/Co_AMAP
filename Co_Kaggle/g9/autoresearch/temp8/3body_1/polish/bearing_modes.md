# Coordinated bearing modes on n=696 and n=801

The numeric audit identified these as the two largest reported-only
score gaps. This test uses only their S13 coordinates, not any reported
packing. Move tilt groups together (common sign offsets, magnitude
groups, or spatial angle gradients). For each proposed angle vector,
solve the center-only separation LP again with that vector fixed.
Search at most 100 LP calls per Powell start, three starts per mode.
The zero vector is always evaluated as a matched control.

Across 1,550 distinct LP calls in six mode/target pairs, no exact
side beats S13. All n=696 modes return the zero-vector LP and an
accepted side of 26.8476318814 versus the incumbent 26.8476303467.
The smallest n=801 LP span differs from the zero-vector control
by only 5.14e-9 and fails all three v20 checks on the same pair.
The other two modes exactly validate but are slightly longer than
the incumbent. A four-tile tilted control verifies the collective
angle mode can produce a real change, 2.04598508 to 2.03799144.
This is a low-dimensional search, not an optimality proof.
No offer or score change.

Reproduce with earlier calibration module paths:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python polish/bearing_modes.py s13.csv polish/bearing_modes_run

The four-tile control uses centers (0.5+1.065i, 0.5+1.065j), i,j=0,1,
all angles 0.046, and the common mode.
