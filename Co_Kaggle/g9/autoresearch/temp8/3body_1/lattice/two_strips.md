# Asymmetric perpendicular tilted bands

Independently implement the geometry in [Karimi's two-strip
preprint](https://www.preprints.org/manuscript/202610.2669), with different
thicknesses, bearings and longitudinal phases for the bottom and right
bands, and an axis-parallel core. The right band gets full height; its
width reduces the lower band and core widths. No external coordinates
or certificate code are imported.

At each candidate thickness, angle and available width, enumerate
longitudinal phase events from each row's two end constraints. A full
height right band is dominated if an equally or more populated band
takes no more width. A thinner band with the same or higher count also
leaves at least as much room for the bottom band and grid. The search
allows an empty strip and compares independently selected bands with
the same-bearing, same-thickness case.

| Side | Asymmetric band pairs | Best independent | Best locked | Straight-row maximum |
| ---: | ---: | ---: | ---: | ---: |
| 15.96288 | 302,544 | 236 | 236 | 236 |
| 15.9828358 | 282,285 | 236 | 236 | 236 |
| 17.9844 | 491,720 | 302 | 302 | 302 |

The best recorded asymmetric designs have no right strip. With the two
angles and thicknesses from Fig. 1 as a scale control, the constructor
rebuilds 2,458 squares within 49.9752 and the three pinned metric routes
accept it. The three target witnesses also pass. This finite bearing
search is not a bound for other angles, interlocking seams, or staircase
band ends. No target count, offer, or score change.

Use the earlier lattice module paths:

    OPENBLAS_NUM_THREADS=1 python lattice/two_strips.py lattice/two_strips_receipt.json
