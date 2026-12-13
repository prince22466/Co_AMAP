# Two-dimensional occupancy without row or seam constraints

Keep tilted S13 skeletons from n=180–182 at side 13.9920. Snap the
other tiles to axis orientation, generate five small correlated center
dilations, and use those centers as a native discrete control. The
augmented pool adds nine offsets per released center and sites from the
regional reconstruction. Sites outside the box or intersecting a
tilted tile are removed. A finite MILP chooses a largest mutually
compatible set without imposing any rows or seams on selected sites.

For axis-oriented candidates, every true pair conflict lies in a
clique inside an axis-aligned unit-sized center window. Enumerate
windows with small positive slack and cover each edge by at least
one clique. Check the returned set independently via Chebyshev
pair distances and all three v20 parser routes. The control selects
four legal candidates from six sites. A larger preliminary offset
bank hit time limits in five of six augmented cases with weak
presolve; those are not used as closed bounds.

All 12 final finite bounds close. Native maximum is 173, augmented
maximum 180. For the n=182 skeleton, both cutoffs reach 179, above
the matched regional maximum of 176 in the tested orientation but
below the intact n=182 layout. No candidates can be promoted. This
rules out the tested sites, not every possible 2D refill. The
remaining gap requires substantially different geometry.

With earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lattice/flex_sites.py s13.csv lattice/flex_sites_receipt.json
