# n115 full-box equal-material transport

Goal: 115 genuinely nonoverlapping unit squares below 11, then at 10.992. Ownership inputs are the pinned S13 n109 and n110 layouts only. Convert their physically occupied material into the same 1,840 equal-weight 2-D sample points for both arms. Every site is free to move; there are no fixed seams, rows, joins or spectator donor tiles. Some starts are broadly anchored by donor centers plus distributed material seeds, others are reconstructed by farthest material sampling. Each target has two nominal sides, two source atlases and three starts, for 12 matched pairs.

Given the present sites, locate material through orientation-aware square-gauge distances with a small axial-bearing penalty. Exact Hungarian matching solves the equal-capacity assignment with 16 samples/site; unconstrained nearest-cost assignment is the matched comparator. Then each site moves toward the actual mass-owning centroid and updates its angle toward the circular-fourth-moment bearing of the material assigned. Those coordinate updates are heuristic, not claims of globally minimizing transport cost. The two arms have identical seeds, cycles and sample budgets, not the same assignment-solver wall time.

**Gate before fitting**: require an actual pinned-v20 verified ≥111-unit compatible subset below the requested width, and on the corresponding full 115-pose configuration a worst pair penetration ≤.14, summed squared penetration ≤.18, and necessary tilt credit ≥5.08 at the portfolio width. Binary SAT-conflict compatibility was solved at all 168 sampled states; all 168 finished optimal for their finite geometry. A bound on these configurations is not a continuous packing bound.

## Result

| Side | Best exact equal-capacity subset | Best exact unconstrained subset | Best final equal-capacity / control squared SAT defect |
|---|---:|---:|---:|
| 10.999999 | 62 | 63 | 1.9714587 / 2.6893549 |
| 10.992 | 62 | 62 | 1.9832004 / 2.6984299 |

Equal capacity improved the squared defect on all 12 paired final states and produced greater median site displacement (.128 vs .063). The improvement was nowhere near physical compatibility. The representatives contain actual whole unit tiles; their small counts are not improvements for those counts. Zero endpoints met the material gate. No full-count fitter, score offer or upload.

All 24 new diagnostic CSVs pass all four pinned-v20 parser routes from their actual saved bytes. The raw S13 n109 input is legal in the Decimal source route at 10.94928958094337, but has the known failure after default pandas; a separately hardened in-memory shadow preserves physical source verification without modifying S13. Raw n110 is legal through all four at 10.99678339663160, above the 10.992 milestone.

Full-scale identity control: using symmetric intratile quadrature at the exact owned n109 and n110 counts, both assignment arms preserve every sample's owner over six complete cycles, with maximum coordinate drift below 4e-15. All four saved identity layouts pass the four parser routes. This distinguishes failure of the 115-target redistribution from failure to represent the known exact donor geometries at their own counts.

## Reproduce

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.n115_material_transport.transport submission_13.csv transport_replay
python -Wignore -m autoresearch.temp8.dotty_1.n115_material_transport.identity_check submission_13.csv transport_identity_replay
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit transport_replay
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit transport_identity_replay
```

Measured 9.036s wall for the target screen and 2.180s for the identity controls. Target `run/receipt.json` SHA-256 `804538fe4fd51d855859c65f28cce65be7e6378c2c72aab6a0a63dc6dbf8af5b`; saved-byte audit `7085a70c7ef21411cc471084deb2c266dd50f9bb196bff468760f5b52b93a21b`. Identity `identity_run/receipt.json` SHA-256 `d868594fe982c0f2c25d0947f0e0038acee0f977f7e9c9843b1d5edd9ef84ab9`.

The branch copy compresses representative diagnostic and control CSVs plus the large receipts. Decompress before auditing saved bytes, or use the replay commands.
