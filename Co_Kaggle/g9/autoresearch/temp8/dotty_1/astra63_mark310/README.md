# n310: marker pressure for any subset of the n308 tilt register

This is an inventory requirement on a particular route, not a bound
on unregistered square packings. The pinned n308 packing comprises
112 tilted roles and 196 nearly upright roles. Center the source
bounding box at (9,9). Keep **any subset** of the 112 original tilted
roles, each with its own center within ±.0013 per coordinate and
bearing within ±.00025 radians. The rest of the pose inventory is
unrestricted. Count how many squares must be **both** outside that
kept set **and** materially nonupright at the scale stated below.

| Width cap | Near-axis bearing tolerance | Counted marked sites with all 112 | Cap with all 112 + only near-uprights | Cap retaining any subset + only near-uprights | Extra off-register nonuprights needed for 310 |
|---:|---:|---:|---:|---:|---:|
| 17.9999 | .000001 rad | 92 | 309 | 309 | ≥1 |
| 17.9844 | .00015 rad | 97 | 304 | 307 | ≥3 |
| 17.965 | .0004 rad | 102 | 299 | 306 | ≥4 |
| 17.925 | .0008 rad | 104 | 297 | 306 | ≥4 |

The first result holds even if some or all of the current tilted
roles are taken out, and any number of near-upright replacements
may occupy arbitrary centers. Thus a direct two-upright fill or a
recut that only retains/drops the old tilted roles and adds uprights
is insufficient. At the stretch width the material exchange must
also provide new nonupright roles outside the tight pose register.
These are necessary conditions only; no cap is asserted if enough
new off-register tilted roles are admitted.

## Method

The container is a square centered at (9,9). Put down 17×17 interior
markers using per-axis pitch p and shifts a,b. Each near-axis unit at
bearing distance ≤ε from the nearest multiple of π/2 contains a
central axis-aligned square of side at least 1/(1+ε). This is
strictly larger than p in every tested chart. The wall-to-end marker
gaps are also strictly smaller than p. Therefore the unit contains
some marker strictly in its interior, at any location. Two disjoint
unit interiors cannot share one.

From the exact stored decimals, use 10²⁴ interval arithmetic to
enclose the source half-extents, bounding-box midpoint, and normals
at all allowed angles. Then certify sites that lie in the interior
of a role throughout its entire allowed pose box. Each mark is
assigned to at most one tilted role; the lower normal clearance and
role identifiers are recorded. With a set S of held role labels and
its certified mark charges d_i, the number of held plus near-axis
units is at most 289 + ∑_(i∈S)(1−d_i). Maximizing separately over
every role's presence gives the all-subset column, without assuming
the selected poses are simultaneously realizable. Charge each
additional off-register nonupright as at most one more tile and
ignore its marker cost; this only weakens the lower bound on how
many such tiles a 310 must have.

## Calibration and reproduction

A tiny coordinate-only padding of the pinned, actual n308 source is
checked directly against all 47,278 pairs and every wall with
outward interval arithmetic. The same saved bytes pass the pinned
decimal, Python-repr, pandas-default and pandas-round-trip evaluators.
The control is not an n310, a score gain or a submission.
No outside coordinate input was used.

From `Co_Kaggle/g9`:

    P=autoresearch.temp8.dotty_1.astra63_mark310
    D=autoresearch/temp8/dotty_1/astra63_mark310
    OPENBLAS_NUM_THREADS=1 python -B -m "$P.mark" > /tmp/mark310.json
    cmp /tmp/mark310.json "$D/receipt.json"
    OPENBLAS_NUM_THREADS=1 python -B -m "$P.control" > /tmp/control310.json
    cmp /tmp/control310.json "$D/control.json"
