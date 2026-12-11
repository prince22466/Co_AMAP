# n91 restart triage: both-axis persistent locks and real neighboring slots

**No score gain.** Audited all 74 owned exact-width n91 endpoints in
n92_collective, with no numerical whole-packing solver, outside coordinates,
or submission. Best known endpoint remains 10.00000400931104.

## Three sharply different restart options

All tile labels below are **zero-based CSV row order**. An x-lock means ten
unit-length cross-sections share an x-coordinate (a vertical test line).
Every archived layout was tested in both axes; the three options below have
x-locks only at the ±.10 rad guard, whereas the orthogonal control has two
x-locks and one y-lock.

| Endpoint | Four-route side | x,y guarded cores | Minimum hitting labels | Lower bound, summed center infinity motions | One-winner/core travel diagnostic |
|:--|--:|:--|--:|--:|--:|
| Closest benchmark, continuation c13 structured | 10.0000040093 | 5,0 | 5 | 1.784274 | 3.568548 |
| Near-width option, continuation c4 structured | 10.0094666793 | 5,0 | 4 | 1.269506 | 2.626978 |
| Two-region option, advance c7 structured | 10.0533213685 | 2,0 | 2 | .575006 | 1.150011 |
| Weak west option, original seed1_2 structured | 10.0768346402 | 1,0 | 1 | .202911 | .405822 |

The last column solves a restricted single-displacer action-cover, allowing
all angles the maximum plateau reduction from ±.10. It is not a necessary
lower bound on packing, a guaranteed feasible collective displacement, or a
candidate. The preceding column is a necessary lower bound if every tile
retains a bearing within ±.10 of its own archived angle. The minimum hitting
counts are exact for the finite guarded core families. Pairwise contact
differences in the audit confirm that the three options have materially
different contacts rather than only redundant parser-level perturbations.

- **Near-width c4:** travel plan [7,45,67,70,72] toward negative x by
  [.258,.695,.088,.892,.694]. After removing those movers, an individual 45
  gate in the archived-width frame clears held material. Clearing additional
  label 80 admits individual 7 and 72 targets with +.0870 and +.1389
  respective SAT margins; independent probes, not mutually compatible.
  Labels 67 and 70 did not acquire a positive one-extra release slot in the
  sampled bank. Use this only for a coordinated carrier/large rephase.
- **Two-region c7:** opposite east/west solutions, 45 toward negative x by
  .325 and 57 toward positive x by .825 in the single-displacer model.
  The east corridor can open after releasing 30 (sampled margin +.00462);
  the west slot needs more than one additional support in the probed bank.
- **Weak-west seed:** sole guarded core [56,57,58,59,60,61,62,70,87,90].
  Within ±.202911 x-motion and ±.10 bearing the old core remains.
  Pure +.405822 x motion of 56 hits 42. Releasing 42 exposes six bona fide
  individual nearby samples: representative displacement (+.78,−.06), final
  bearing about −.100003 rad, held complement margin +.01258. **Do not make
  an exchange of 56 and 42 alone the main repair:** 29 complete two-pose
  sampled compatibility trials all recreate a persistent lock after 42
  returns. Three extra-label alternatives [87,88,59] respectively gave
  36, 0, and 36 valid finite-bank joint slot triangles, none removing the
  persistent lock. These are bounded bank results, not continuous exclusions.

Median contact comparison is not used as a proof; exact slot witnesses use
SAT with a positive guard against every held polygon. Neither the c7 east
45/30 nor the c4 7/80 or 72/80 bounded return banks give a compatible pair
while all other original tiles are held. Open individual locations are not
proof that the displaced partner has a place to go. The orthogonal control
is still wider (10.0836585057) and its 87 gate needs both directions and
multiple additional supports; no advantage over the three choices.

## Basis and replay

For a tile at folded bearing θ, its central chord plateau has half-width
(cos θ−sin θ)/2 and cross-section length at least 1 there. Replacing the
bearing by its largest folded value within ±.10 and eroding by the
center-motion guard guarantees a subset of the plateau. Ten intersecting
plateaus contradict a side under 10. Every persistent lock must be
affected, so the exact hitting set supplies a necessary size, and a
disjoint-family sum of half-overlap radii lower-bounds the sum of center
infinity motions. Both axes are checked at each configured guard.
The high-precision audit recomputes 16 guarded radii from the original CSV
decimal paths at 70 digits, not from the archived lock receipt; every
computed guard is more than 3.09e−8 below its corresponding unrounded one.
The five shortlisted/comparison input CSVs additionally pass raw decimal,
Python float, default pandas, and pandas round-trip routes through pinned
v20. A positive slot is numeric guarded geometry, not an accepted n91 CSV.

Run from the G9 project root:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    A=autoresearch/temp8/dotty_1/n92_collective
    O=/tmp/void92-restarts
    python -m autoresearch.temp8.dotty_1.ultra_92_restarts.triage "$A" "$O"
    python -m autoresearch.temp8.dotty_1.ultra_92_restarts.report "$A" "$O"
    python -m autoresearch.temp8.dotty_1.ultra_92_restarts.relay "$A" "$O"
    python -m autoresearch.temp8.dotty_1.ultra_92_restarts.three_relay "$A" "$O"
    python -m autoresearch.temp8.dotty_1.ultra_92_restarts.audit "$A" "$O"

Main receipts: inventory.json (74 cases), geometry_report.json (5 inputs,
signed actions, blocker samples), audit.json, relay.json, three_relay.json.

Large JSON reports are archived as `*.json.gz`; decompress with `gzip -dk` or regenerate with the replay commands.
