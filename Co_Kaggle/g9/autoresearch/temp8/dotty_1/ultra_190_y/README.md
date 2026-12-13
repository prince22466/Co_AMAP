# n190: independently bearing Y-hub cores and guarded 2-D apertures

**No score offer and no credible 190-tile route in this material architecture.** Targets: 13.99995 (strict sub-14) and 13.992 (milestone). No S13 centers, external coordinates, remote writes, donor crops, or numerical pose fitting.

## Material architecture

Start from one genuine unit-square hub. Each of three nonparallel outward normal directions places an independently bearing seed square by its support point on the matching hub support, with a tiny guarded contact gap. Grow outward in the seed's own orthogonal coordinates as a tapered branch. Its width profile changes with station; an optional lateral slip shifts each station before applying the wall and angular-sector tests. Keep only the four-neighbor connected arm component of the seed label. All tiles are ordinary unit squares. No arm contains a 14-label spanning row: the nominal form is a short, turning three-arm junction, not a perturbed 14×14 signed-separator grid. A full core is independently checked for pair separation and box containment before it contributes to any report.

A finite tagged set selects ray directions, relative branch bearings, taper, hub pose, and lateral slip. **270/486** tagged candidates per width produce the modeled guarded three-arm material. Tags rejected during construction are not claims about other realizations of the unbuilt branches. Surviving core counts are 59–77. There is no assumption of connectivity after allowing the independent robustness motions described below.

## 2-D aperture upper, including continuous motion

For axis filler, subtract the Minkowski sum of each tilted core square and a centered axis unit from the axis-center wall box. This gives the entire legal translation aperture, not a bank of suggested axis poses. Around every chosen two-dimensional strike intersection, clip the aperture into its actual marker-center window. A marker is usable only if the clipped region has a component. The strike mesh has all gaps, including wall gaps, strictly below one, so every axis square must contain at least one intersection in its interior and can be assigned a distinct marker.

For each component, retain its coordinate extrema. Two options from separate markers are incompatible if even the largest x **and** y center separations are below one; options for the same marker are exclusive. A verified clique partition bounds how many options can be used simultaneously. Independently, the viable markers form edges of a row/column flow network with residual chord capacities. Each actual axis tile contributes a full unit of length on every selected strike through its interior. The smaller of the clique and flow counts is a two-dimensional upper, not a constructive result.

For robustness each core tile may shift independently by up to **±0.015 in each coordinate** and rotate by **±1°**. A nominal Minkowski obstacle is eroded inward on every face by the support of the center-shift box, the angular vertex-displacement bound, and an extra guard. Every eroded obstacle is still inside every physically possible actual obstacle. The clipping walls/marker windows are relaxed slightly, so deleting eroded obstacles cannot suppress a genuine feasible placement even at contact. Independently, uniform shrinking of the nominal square by the Euclidean shift and rotation bound gives a common covered footprint; its chord length and strictly occupied markers provide a cheaper whole-family upper. Rotation envelopes and graph cuts are double-precision with conservative guards, not directed interval arithmetic. These capacities cover arbitrary positions of remaining **axis** tiles, not arbitrary orientations for the filler.

## Result and stop criterion

| Width | Nominal Y cores | Initial nominal axis-fill cap | Robust cap over all 270 cores | Robust 2-D cap for leading 18 | Best actual legal count / side |
|---:|---:|---:|---:|---:|---:|
| 13.99995 | 270 | 172 | **179** | **168** | 144 / 13.798795548491 |
| 13.992 | 270 | 172 | **178** | **168** | 144 / 13.795456548491 |

The best physical assembly uses 69 core units and 75 actual axis fillers. Maximum reported aperture-capacity and maximum physical counts are separate calculations. A successful extension of **any** audited robust template would require at least 11 (strict) or 12 (stretch) *additional non-axis* fillers beyond the core, even before proving those added units can be placed. The leading 18 refined shapes need at least 22 such extra tilted units. That is not a credible route based on minor aperture repair. This is reason to abandon this branch geometry, not a general n190 obstruction; no numerical fitting was attempted.

The audit independently handles the exact zero orientation of some core squares by using a full side-length chord only in strict interior. It reproduces every old nominal flow, with no axis boundary equality in **22,932** line/axial-core combinations per width; nearest boundary distance is >0.02167. All **72** archived exact and expanded 2-D aperture/clique checks replay, and both actual assemblies pass direct decimal, Python float strings, pandas default, and pandas round-trip under the pinned v20 scorer.

## Replay

From the G9 project root with the pinned v20 scorer:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n190-y
    python -m autoresearch.temp8.dotty_1.ultra_190_y.aperture "$R"
    python -m autoresearch.temp8.dotty_1.ultra_190_y.family_audit "$R/report.json" "$R/audit.json"

Requires NumPy, SciPy (integer sparse max flow), GEOS C library, pandas, and shared strike/SAT and scorer utilities. Primary artifacts: aperture.py, family_audit.py, verified/report.json.gz, verified/audit.json.gz, and the two verified/assembly_144 CSVs.

The parent replay produced byte-identical primary, audit and two witness files.
