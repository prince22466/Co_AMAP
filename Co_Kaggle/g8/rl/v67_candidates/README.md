# V68 and V69: two experiments from V67

These are independent candidates from the merged Version 67 notebook (Git commit
`9a67df6706a3f3faa091deb653bf20eaa7b9d42c`). They do not change V67,
V53, or the Kaggle inference gateway. Neither has been submitted to Kaggle.

## V68: room recovery and holiday detection

- **Room recovery (`v68.py`).** Bring one demonstrably slow cold room per AHU
  forward into the three-to-four-hour window. Require at least three recent,
  comparable room temperature transitions following sustained strong heat
  requests, with the V67 observation lag accounted for. Retain the originating
  command's weather, tank and room context; discard lag history across a clock
  gap and reject evidence taken while weather or tank conditions changed sharply.
  Raise only the lower
  target and cap the increment at the observed warming and 0.25 °C per step.
  Preserve V67 when the evidence is missing, outside that window, and during
  normal final recovery. Observed warming is a proxy for response under similar
  conditions, not a heat meter or a guarantee of reaching comfort.
- **Holiday detection (`holiday68.py`).** Learn a shared arrival delay only
  after a continuously observed workday produced a first arrival later than
  V67's original holiday trigger. On later mornings subtract the observed delay
  before scoring emptiness; use bounded standby while the two scores disagree.
  A building without supporting evidence keeps the V67 inference. One observed
  occupant vetoes closure, including a weekday visitor during nominal service
  hours. Empty headcount alone cannot reveal an unscheduled holiday before
  opening, and extreme delays may fall outside V67's six-hour evidence window.
  A fixed 90-minute grace was tested and rejected: it raised local
  Thanksgiving-through-Friday loss by 6.63% and cold occupied room-steps from
  19 to 67 in one matched window.

V68 does not change emergency dispatch thresholds. V67's physical schedule
still drives thermal-model learning; the inferred schedule only affects control.

## V69: measured tank and shared plant

V69 leaves V68's room/holiday policy out. Use the other air handlers' current
planned water requests to assess the shared pump, and a supported measured
tank state to assess delivered reheat. The changed decision is a guarded
first-action rerank, not a joint multistep plant model. The gas veto checks the
observed and estimated tank endpoints and all coil-saturation breakpoints in
between. The room-deviation and electricity checks remain first-step model
guards. The inherited MPC continues to propose and forecast alternatives. Keep V67 on unsupported plant
states or when no eligible improvement is found.

## Reproduce

From the repository root, with the local stock simulator dependencies:

```bash
python -m Co_Kaggle.g8.rl.v67_candidates.export --check
python -m unittest discover -s Co_Kaggle/g8/rl/v67_candidates -t .
python -m unittest Co_Kaggle.g8.submissions.test_v67_weekend
python -m Co_Kaggle.g8.rl.v67_candidates.compare --out stock_windows.json
python -m Co_Kaggle.g8.rl.v67_candidates.compare --late-arrival-stress --out late_arrival_stress.json
```

Omit `--check` to regenerate the standalone notebooks. The comparison verifies
identical occupancy and timestamps, validates every action, and reports
command divergences separately from occupied room-step violations and weighted
loss. These are development windows, not full 8,640-step episodes or leaderboard
results. A decline in emergency calls alone is not a comfort improvement.

## Results

All 61 tests passed (38 incumbent and 23 candidate/export tests). Synthetic
end-to-end observation traces reached early room recovery, delayed-arrival
standby and the joint-boiler rerank and changed actual command arrays. They
are exercised branches, not measured savings.

On the [five matched stock windows](stock_windows.json), both exact candidate
notebooks matched all 2,940 V67 action steps, weighted score components, and
occupied temperature event counts. There were 109 cold and zero hot occupied
room-steps per controller. Two windows overlap; none is a complete scenario.
The post-guard result establishes fallback, not better stock performance.

An additional recovery-only diagnostic (Fairbanks 2, 96 hours from February 5
at 06:00) matched every V67 command and every occupancy observation. Both
arms reported loss 0.04016342 and 244 cold room-steps. Of 48 early decision
ticks, 36 had at least three stored sample vectors before room/context filters;
no room passed every condition. This isolates the recovery component, which
did not contribute a measured stock improvement.

A separate [late-arrival stress](late_arrival_stress.json), not stock scoring, moved the Fairbanks 8
occupancy generator's earliest arrival from 06:00 to 08:00, without changing
HVAC opening. Both policies observed the first person at 08:05 on both days.
After seeing the first day, V68 changed 152 of 480 action steps, reduced cold
occupied room-steps from 49 to 18 and loss from 0.07599181 to 0.06331541
(−16.68%). Weighted energy cost fell 0.54%, but carbon rose 0.32%. This is
evidence for the specific late-arrival mechanism, not a held-out score or a
joint energy-and-carbon improvement.
