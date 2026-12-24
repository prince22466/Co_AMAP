# V71 review patch: coherent slew support and contradiction invalidation

**Corrected canonical experimental V71, not an accepted submission.** Historical V71
(`e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23`)
is immutable and remains the parent of V72, V73 and the timing-only learned
tank research. The exact historical notebook is archived under experiments/historical_e119; canonical V71 now holds the corrected code. This release does not change historical native V68 planning, dependent notebooks, model weights or evaluation evidence. The patch-development stage used synthetic tests only; a subsequent 1,160-step exposed Denver5 replay checked the exact corrected notebook, without fresh holdout or full official evaluation.

## Reproduced defects

The independent review found two actual organizer-entrypoint failures in
the published notebook. The regression fixtures use synthetic public
gateway observations and explicitly seed the previous measured-rate and
heating-day histories; they do not have private labels or real-world
performance data. Both historical failures reproduce and both fixes use
the same input conditions, typed action space, and organizer PolicyAgent.

| Case | Exact published e119 | Review candidate |
|---|---|---|
| Previously learned 2.5/0.5 K per 5 min; native target 310 K from 310.5 K, but next measured tank stalls at 310.5 K | admits fresh 310.0009765625 K floor hold, stale rates unchanged | invalidates before admission; emits native 310 K, no fresh hold, no sticky fault while no physical surplus |
| Supported sample at exactly 5 K, native cool 311→310.5 K | uncertainty upper 5.00006103515625 K, admits 310.0020751953125 K hold; next active step rejects backup and counts one unprotected gap | uncertainty-expanded interval is unsupported; emits native 310 K; next active native 350 K, zero active gap, zero rejected/unprotected |
| Consistent interior 2.5/0.5 K evidence | existing small retention behavior | actually emits 310.0009765625 K hold; immediate positive-flow request uses native 350 K and representable service compensation: one compensated active gap, no rejection/unprotected |

## Narrow changes

See `storage_optimizer.diff`, not a rewritten controller:

1. **Validate the previously issued physical command before appending
   current slew evidence.** For adjacent valid five-minute observations,
   compute the reachable previous-command transition using that direction's
   already supported uncertainty interval, including clipping at the
   commanded setpoint. Compare the observed physical tank with it to the
   existing 4-EPS measurement/serialization tolerance. Should a direction
   lack identified support, check only the stock monotone 0–5 K reachable
   envelope, not an invented learned rate. A no-change command also cannot
   physically justify a changed temperature outside the tolerance. A
   contradiction discards both directions and future hold history *before*
   admission, learns only from fresh valid observations, and increments
   `rate_transition_contradictions`. A partial identified direction can
   be invalidated even if the other direction is still unknown.

   If the previous step had been modified or physical retained inventory
   was outstanding, contradiction remains a sticky scenario fault and
   unverified state, with actual-measurement dispatch. It does NOT mean
   the actual surplus immediately vanished; the existing unverified-active
   counter records subsequent service with lost reference. If there was
   no intervention or outstanding gap, support is recoverable: the regression
   uses three fresh rising and three fresh falling observations to reacquire
   2.5/0.5 K without clearing a real sticky failure.

2. **Use one bounded slew domain for support, admission and backup.** For a
   stable window of ≥3 full-step measurements, require both uncertainty
   endpoints (min − EPS, max + EPS), not only the median/sample, to be
   finite positive and ≤5 K. Do not truncate an unsupported upper
   uncertainty endpoint to 5 to manufacture support. This applies equally
   to heating and cooling. The support validator requires ordered
   two-endpoint intervals and the estimated centers inside them. Active
   transaction and prospective storage admission use that same check.
   Exact sensor-uncertain 5 K is denied; the boundary with upper endpoint
   exactly 5 K is legitimate. Existing physical risk cap, packed native
   target checks, same-target continuation and coil compensation otherwise
   unchanged.

Both limits are from V71's existing stock uncertainty/transaction
assumptions, not a new city-specific decision rule. The controller does
not learn the actual future slew contract from just a few observations:
support still reflects an empirical stock-model assumption and future
contradiction can cause unresolved inventory. No claim of global plant
correctness or guaranteed performance.

## Exact artifact and validation

- Published e119 notebook preserved SHA-256
  e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23.
- Corrected canonical notebook SHA-256
  6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456.
- Rebuilt byte-identically from unchanged pinned V68 notebook with
  [build.py](../../build.py) and [storage_optimizer.py](../../storage_optimizer.py). Controller prefix and original
  submission entrypoint code cell unchanged.
- `tests_receipt.txt`: all 8 preexisting V71 regressions plus 7 additional
  organizer regressions pass (15/15). Covers original failing and repaired
  gateway cases, legal upper/lower uncertainty corners, partial directional
  support, actual positive hold+immediate active compensating backup,
  recovered fresh evidence and sticky fault on an outstanding held surplus.
- `unchanged_e119_shadow_tests_receipt.txt`: all 24 prior learned-tank
  prototype/evaluator/shadow tests pass on **original unchanged e119**.
  These are NOT validation of an integrated shadow on the review candidate.
- Subsequent **actual exposed Denver5 1,160-step** replay: all corrected
  action hashes and rewards exactly matched the archived reference e119
  trace. Aggregate weighted energy/carbon/comfort means exact. 200 hold
  ticks, two spells, 12 compensated active gaps, zero rate contradictions,
  unprotected/unverified gaps or rejected transactions. See
  [aggregate-only receipt](corrected_replay_aggregate.json), SHA-256
  1d4ed58b3f7163569ca75f07f8c6be528e93f65e594bad96d3ae6a61eae72556. No new historical baseline arm, fresh independent,
  full simulator episode or calibration was run. No claim that storage
  optimization performance improved, or that exact parity generalizes.
  Patch can change hold decisions intentionally.

Reproduction from the repository root (exact compatible organizer checkout):

```sh
python Co_Kaggle/g8/other_training/v71/build.py --repo . --out "/tmp/v71-review-rebuilt.ipynb"
python -m unittest discover -s Co_Kaggle/g8/other_training/v71 -p 'test_*.py' -v
```

The test helper automatically resolves the exact historical e119 notebook
relative to the tests. In a separate staged historical checkout, set
`V71_REPO` to the organizer checkout and `V71_CANDIDATE` and `V71_PUBLISHED`
to the respective corrected and archived notebooks. For previous shadow
reproduction, specify archived e119 (not canonical) in V71_CANDIDATE.

The test helper deliberately intercepts only relay transport, executes actual
organizer PolicyAgent, and invokes choose_action with synthetic observations.
All actual emitted command vectors are checked against its typed legal
action space. These are targeted regressions, not a complete safety proof.
