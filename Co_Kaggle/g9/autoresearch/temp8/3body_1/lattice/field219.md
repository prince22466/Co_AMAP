# Transfer the spatial bearing field to n=219

Assign S13 n=210/211 centers to nearest unique 15-by-15 sites via
minimum squared-distance matching. Retain all assigned sites and
enough unmatched sites for 219 total, so the grid loses exactly six
unused sites. Initialize the center halfway from its assigned site
to its donor. Compare the donor's spatial angle field with an angle
permutation and a zero-angle control. Every matched triple uses
identical centers and vacancies. Nontrivial input angles stay near
their starting values in the first stage, then all angles move.
Three stages use 15.05, 15.015 and 14.990 plus hard separation LP
and independent pinned v20 checks.

| Arm | Certified runs out of 10 | Best side |
| --- | ---: | ---: |
| Spatial | 5 | 15.00111502 |
| Permuted angles | 8 | 15.00086026 |
| Zero angles | 3 | 15.00061144 |

The side threshold is 14.990 for the diversified portfolio and
15.000 for the grid baseline; neither is beaten. The spatial arm
has worse median residual than permutation and zero-angle controls.
The control recovers a slightly spread 3-by-3 layout to under
3.000001, accepted by all three pinned v20 routes. The tests do not
rule out different deficit-six topologies. Do not spend more starts
on this donor-to-grid angle transfer. No candidate or score change.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lattice/field219.py s13.csv lattice/field219_receipt.json
