# n190: whole-box winding bands

A donor-free 2-D construction, not a row grammar, static donor graft, or 1-D assignment. Each winding is a nested rounded-square offset curve with coherent straight pieces and tangent curved corners. We vary global corner radius/curvature, centerline spacings, independently phased pitches around each winding, offset, and an alternating tangent modulation. Curved corners use an arclength clearance correction motivated by the adjacent tangent-circle separation formula. All generated poses are full unit squares. Wall support at each pose is respected by clamping centers before the pair checks. Circular windings and sharp-square windings use the same registration counts and sampler. None requires external or donor coordinates.

Predeclared: 1,600 configurations per arm at 13.999999 and 13.992, at most two CPUs, no fitting unless the rounded material gives ≥184 exact units and the optimistic angular credit from adding the missing units could sustain 190. This is a gate, not a score claim.

## Results

| Side | Rounded actual / guarded upper | Circular actual / guarded upper | Sharp actual / guarded upper |
|---|---:|---:|---:|
| 13.999999 | 126 / 132 | 101 / 105 | 161 / 161 |
| 13.992 | 126 / 132 | 100 / 104 | 161 / 161 |

The number of optional poses alone reached 195/194 for rounded windings. However, the best rounded bank contained 108 strict cross-band conflict edges versus only four within-band edges. Legal rounded examples have 126 units at 13.985733658565154 and 13.97793821668572; all seven saved CSVs, including controls and a 169-unit upright grid sanity test at 13.00000144, pass original decimal, Python float repr, pandas round-trip, and pandas default transport through pinned v20.

Across all 9,600 finite registrations, a partition into strict-overlap cliques bounds the count of compatible poses. The upper proof uses only positive penetrations >3e-8, whereas witness selection forbids near-contact pairs for transport cleanliness. Independent Python verifies the geometry and all clique relations on the shortlisted banks, including maximum-bound representatives, and solves their compatibility graph separately. The bound is for tested material only. No n190 witness, fitter or upload.

## Motion diagnostic on unchanged rounded banks

Every unit square moved at most `d` per center coordinate and at most `e` radians contains a fixed concentric square at the original pose of side `sigma = (1-2*sqrt(2)*d)/(cos(e)+sin(e))`. The two contributions are Euclidean center uncertainty and the rotated inset's support. Any guarded collision of the insets forbids coexistence anywhere in those individual motion neighborhoods, even with no wall constraints during the motion. Clique covers of those true smaller support regions cap all 1,600 original rounded banks separately at each width:

| Side | ±.025 / .02 rad | ±.06 / .06 rad | ±.10 / .08 rad |
|---|---:|---:|---:|
| 13.999999 | 179 | 189 | 194 |
| 13.992 | 179 | 188 | 194 |

The larger neighborhood is unresolved, not a candidate. The original, small, and moderate tested neighborhoods cannot reach 190. Do not retry modest fitting on these materials.

## Reproduce

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.n190_winding.winding winding_replay
python -Wignore -m autoresearch.temp8.dotty_1.n190_winding.robust winding_robust_replay
```

Source: `winding.cpp`, `winding.py`, `robust.cpp`, `robust.py`. Stable point-geometry and four-parser archive `guard_run/receipt.json` SHA-256 `b95018af6f4d5490e58a919048b0b374b9e202d7dda833c317533e981ead9cbe`, including C++ raw SHA `8fa7ae1bb9c4378fadbcd0536c88340a533febcd44ad3f1b90eb2e0ace546a3a`. Motion `robust_run/receipt.json` SHA-256 `56d6a77a500752cc4e9b221f96254d6f6c0922a7825637bbc0c9d06518635f2a`. The main C++ scan took 2.527s, exact audit 1.213s, and full motion diagnostic 8.086s wall.

The draft branch archives the main large receipt and all seven CSVs as gzip; decompress before saved-byte audits. Parent full path reproduces the saved output hashes.
