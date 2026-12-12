# n91 coherent multi-region release, then zero-core reclosure

Keep the n92 campaign behind a legal **n91 < 10** gate. Inputs are exact owned 91-square endpoints: the weaker-lock source `n92_collective/run/seed1_2_structured_91.csv` (10.076834640183167) and the distinctly narrower `n92_collective/advance_run/cycle11_structured_91.csv` (10.03498309209217). There is no imported shape, resized tile, n92 run or upload.

Choose three disjoint ten-member actual/latent flat cores. The weaker source uses its one real core plus two latent cores; the narrower source uses three actual cores. Each set nominates two opposing transverse handles with unequal movement allowed by wall slack. Move each handle together with four linked nearby full units as a rigid lobe, rotating about a local center and translating the exact lobe relative to the starting arrangement. Six disjoint lobes therefore move 30 true unit squares before fit. Reverse-release controls use the same local groups and angle magnitudes with the opposite phase. All poses relax afterward; intermediate poses can overlap and are not represented as a continuous legal motion. Persist the original pairwise interval cuts and add newly encountered enough overlap intersections, instead of mistaking displacement of an old same-size core for removal of all cores.

## Physical result

Coherent release physically broke all three originally nominated sets at the kick in all six trials. Exact width endpoints were not competitive with the historical near-10 family. However, the reverse control incidentally found **new exact zero-ten-core material**: 91 squares at **10.102107864570717** and **10.107908793487283**, each with all its three nominated cores absent. All 74 accepted-valid historical archived alternatives examined before this checkpoint had at least one tenfold flat-core, so these are distinct physical starts, not a score gain.

Run one bounded matched contraction on those two exact zero-core starts. At each step compare the same verified parent with and without persistent core cuts, preserve only physical four-route exact zero-core improvements in the shared parent, and stop after four stale steps. The guarded branch adds candidate core cuts when new latent cores form; the unguarded comparison does not. Results:

| Endpoint | Verified n91 side | Ten-core complete absence? | Largest explicit polygon line load x / y |
|---|---:|---|---|
| Best zero-core initial release | 10.102107864570717 | yes | 10.0937813881 / 10.0711733690 |
| Best zero-core contraction, unguarded | 10.090252766157114 | yes | 10.0902414763 / 10.0646002572 |
| Best zero-core contraction, guarded | 10.091512616171897 | yes | 10.0788586764 / 10.0806286992 |
| Narrowest contraction, rejected into topology ladder | 10.07380640806422 | no | 10.0727255499 / 10.0715961615 |

Absence of flat tenfold overlap is not total-chord capacity: the independent rotated-polygon sweep still loads >10 on both axes at every new exact endpoint. The topology audit independently sorts the interval endpoints, rather than relying on selected optimizer cuts. The narrowest zero-core state has a brittle minimum ten-core separation gap **1.45e-7** (y axis). The slightly wider guarded alternative `contract_run/seed0_3_core_guard_width_91.csv` has gaps **.001236 x / .005581 y**; it is the better topology-protected restart unless physical width alone is the goal. The radius against independently changing either endpoint of every flat interval is half the gap.

All **49** archived new full-unit CSVs pass all four pinned-v20 parsers from saved bytes. None is below 10. The historical 10.000004009311043 remains the best near-grid but locked control. No score gain, n92 search, or Kaggle upload. Do not retry the same coherent releases/guarded contraction without a new count-carrying mechanism.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
A=n92_lobes_replay
M=autoresearch.temp8.dotty_1.n92_lobes
python -Wignore -m "$M.lobes" autoresearch/temp8/dotty_1/n92_collective "$A/run"
python -Wignore -m "$M.contract" "$A/run" "$A/contract_run"
python -Wignore -m "$M.topology_audit" "$A" "$A/topology_audit"
for x in run contract_run; do
  python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$A/$x"
done
```

Measured 5.146s and 8.923s wall for the released and shared-parent guarded stages, ≤2 workers. The native `shear.so` is generated and used only as a **full-square zero-shear** evaluator, not an archive deliverable. Stable receipts: release `72d2ae9acad415cb444983314138890a51136fc82c9479d4ce224aa24cfe79e3`; contraction `ce310a36344f0f4527796e01e615a5ec28015f065ae1314bb4a3ef23f97452d4`; independent topology `e75f6babd7438804043e602369a56d48c2d3d843da1d06b4a5b286e1432736d2`; archived-byte route audits `ea6b211603495ccfff6569ebfdb04766a921c3c248b08874e9e9f76c4c2434cf` and `4a366c1b95f54f47b5c285ae4ddfe0c869d3e5e8d55fe239e5cfcad601734da6`.

Large JSON reports are archived as `*.json.gz`; decompress with `gzip -dk` or regenerate with the replay commands.
