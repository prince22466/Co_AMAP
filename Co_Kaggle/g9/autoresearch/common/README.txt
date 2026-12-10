Shared square-packing research tools
====================================

Run the Python modules from the repository root. The tools were tested
with Python 3.12. Install the shared dependencies into that environment.

    python -m pip install -r autoresearch/common/requirements.txt

Scoring and verification
------------------------

official_v20.ipynb is the published Kaggle metric, preserved byte for byte.
metric_v20.py checks its SHA-256 before loading the code. The shared
scorer calls that metric on each present puzzle and applies its fallback
score for absent groups. It retains coordinate and side-length decimals
as text and writes output to an explicit new directory.

    python -m autoresearch.common.score_official --smoke
    python -m autoresearch.common.score_official submissions/submission_8.csv --output-dir autoresearch/run_full_score

The upstream notebook is licensed under Apache 2.0. See
LICENSE-APACHE-2.0.txt and the original source.

https://www.kaggle.com/code/metric/squares-in-squares

For new layouts, use certify_deltas with a verified baseline CSV, its
result JSON and its decimal side table. The verifier checks the hashes of
both inputs, compares the side totals, filters candidate groups by geometry,
and runs official v20 checks on the promising groups. The output directory
contains candidate.csv, deltas.csv, submission_details.csv and result.json.
Use the candidate and its two verification files as the next baseline.
Omit alternative CSVs to validate and reproduce a baseline as a dry run.

    python -m autoresearch.common.certify_deltas --baseline submissions/submission_8.csv --baseline-report autoresearch/common/records/2026-12-07/submission_8.json --baseline-sides autoresearch/common/records/2026-12-07/submission_8_verified_sides.csv --output-dir autoresearch/run_delta

Append alternative CSV paths to that command to evaluate new candidates.
Both commands accept --workers to control parallel CPU verification. Use
a fresh output directory for each run. result.json is the verification
receipt and is written after the coordinate and side files.

Geometry and search primitives
------------------------------

geometry.py has CSV group parsing, bounds, the geometric score and row
writing. Use save_candidates to write candidate groups in submission CSV
format. polish.py has array geometry, the separating-axis LP, and the
clearance and refinement functions used in temp1. Its proposals can be
passed through the official verifier before merging.
Pass fixed_side to linear_step to minimize a shared violation slack
inside a prescribed box. An optional face_window limits randomized face
choices to a region. Use the nonlinear geometry to check each LP step.

cpp/ contains packing_geometry.hpp for geometry, crop_windows.hpp for
translated rectangular windows, and layer_matching.hpp for compatible
unions of two layers. It also contains the CPU packing energy
implementation and the OpenCL relaxation kernel. The CPU implementation
exports packing_energy and can be built from source on either platform.

    g++ -std=c++20 -O3 -shared -fPIC autoresearch/common/cpp/pressure.cpp -o /kaggle/working/pressure.so

On Windows, use g++ with -std=c++20 -O3 -shared to produce pressure.dll.
The Kaggle notebook in this folder is the reference notebook for future runs.

For short restart screens, link screen_pressure.cpp and pressure.cpp into
the same library. screen_pose accepts an in-place array of center and angle
triples centered in the target box, runs a looser repair followed by a
target-box repair, and returns loss, maximum violation, and gradient
evaluation count through the three-element stats output. See
../temp4/restart_sweep.py for a CPU batch driver and the ctypes signature.

Fixed-contact LP and row exchange
---------------------------------

contact_lp.py builds a fixed-angle separating-face model with Contacts.
It also provides the LP and mixed-integer variants used by the Temp 2
face-switch runner. Use WallSweep in warm_lp.py to update the wall bounds
of one model and reuse its simplex basis. It checks the original-matrix
residual and retries with a cold solve when needed. Install the optional
highspy dependency before importing warm_lp.py. On Python 3.12 for
Windows x64, use the pinned wheel in highspy-windows.txt.

    python -m pip install --only-binary=:all: --no-deps --require-hashes -r autoresearch/common/highspy-windows.txt

axis_lp.py provides AxisModel and reflow for moving upright rows along
one coordinate while tilted squares stay fixed. reflow takes an n-by-3
array of centers and angles in radians and returns a layout and step
timings. Pass any shorter layout through v20 before merging.

cpp/row_exchange.cpp searches upright row offsets against a fixed tilted
band and combines compatible positions using bipartite matching. Each
input layout starts with a line containing target count, reference side,
seed label, and seed count. Follow it with one x y angle line per square.
Angles are in radians, and seed labels use lowercase letters, digits,
and underscores. The runner reuses conflict checks for repeated row
placements and skips a second upright-angle cutoff when it produces the
same classification. Trial counts include the plans actually evaluated.
Full-count layouts are written separately.

    g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/common/cpp/row_exchange.cpp -o row_exchange.exe
    ./row_exchange.exe --check

See ../temp3/README.md for the benchmark and a complete experiment replay.

Dated records
-------------

records/2026-12-07 contains the submission 8 v20 score, verified per-size
sides and the delta decisions that led to it. The canonical coordinate file
is submissions/submission_8.csv. The dated proof refers to the original
full replay and exact delta evidence retained in temp1. The frontier table
uses submission 7 and the public v70 record snapshot from temp1. Its
record sides serve as targets, and source rows identify the record teams
and dates. The benchmark JSONs report the local CPU and GPU timings.

Add new dated snapshots alongside this one when the verified baseline or
the public frontier changes. Store per-run generated files with each run.
The Temp 2 handoff is in ../temp2_records.md, and its verified candidate,
receipt and side table are together in ../temp2/best/.

records/2026-12-09 contains the v20 receipt and side table for the
canonical submissions/submission_9.csv, the verified Temp 3 alternate
seeds at n=456, 499, and 730, their v20 checks, and the LP benchmark summary.
The alternates are search inputs. Their sides exceed Submission 9 at
those sizes. See ../temp3_records.md for the handoff and detailed trials.
