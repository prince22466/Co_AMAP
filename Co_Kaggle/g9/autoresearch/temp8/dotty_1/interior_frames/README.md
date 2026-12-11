# Internal versus external frame growth from blind n18

**No score offer.** Can the independently recovered n18 motif be transferred to the 53-square family by adding full rows and columns at internal cuts, rather than outside the layout?

Predeclared count/length is 53 at the loose 7.840588089976999 recovery gate (S13 n53 is 7.8228756555323). Opening a three-unit vertical and horizontal strip translates each tile's center according to that tile's cut ownership, with no resizing or angle changes. Test all pairs of center-rank cuts, keeping either all 18 or only the eight that are tilted more than 1°. Refill with the known continuous row-interval algorithm in two directions, allowing independent restaggering on either side of the midpoint or the shifted cut. This is a finite row-family search, not an upper bound.

* All 361 whole-layout and 81 tilted-only cut pairs were legal before refill. Best counted outputs 48 and 47. Neither beat its own same-refill exterior control.
* A stronger control, the explicit three-width exterior frame, reached 51 at **7.822875822896397**. This confirms the refill method leaves usable capacity on the table; even the stronger control misses 53. No claim about unrestricted or non-row refill.
* The analytic n5 recovery control and all retained outputs passed direct, Python float, pandas default-and-save and round-trip-and-save checks. No incumbent n53 coordinates were used.

From `Co_Kaggle/g9`:
```sh
OPENBLAS_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.interior_frames.cuts autoresearch/temp8/dotty_1/contact_branches/run/best.csv interior_frames_run
```
