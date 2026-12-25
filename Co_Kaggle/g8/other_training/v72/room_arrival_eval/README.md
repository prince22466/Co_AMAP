# V72: room-arrival evaluation correction

**Research-only retrospective benchmark and prospective scoring contract.** This does not change model weights, the canonical corrected-parent V72 notebook, or the original frozen evaluation. No new simulator episodes, fitting, threshold selection, controller promotion or Kaggle score claim. The former building-opening metric remains an accurate historical building-level metric; it is inadequate as an evaluation of individual room arrival timing.

## Method and exact label alignment

At decision `t`, the observed public count describes `[t−5m,t)`. The rewarded occupancy describes `[t+5m,t+10m)`. All twelve legacy diagnostic archives pass exact receipt hashes and `count_action[:-2] == count_now[2:]`; paired occupancy labels, times, room ordering and raw schedule match. Define a room event at the start of its first positive rewarded interval following at least 60 observed vacant minutes. This is a five-minute interval event, not an exact human entry time. 60 minutes is an evaluation cohort definition, not an operational controller constant. Short observed vacancy episodes are separately scored at arrival only; initial occupied or incomplete lookback is censored. Each long event is assigned once to building-after-vacancy, within-already-occupied-building, same-day room reopening (priority), or other building transition. At most one event per room per long lookback; simultaneous arrivals in different rooms count separately. First-hour tails are counted only while the room is occupied, with incomplete windows marked. The archived building opening windows and historical receipts are unchanged.

`room_events.py` verifies original e119 and earlier V72 source/model/freeze hashes. It scores V72 factual shadow on **V71's same causal observations** separately from V72's actual closed-loop trajectory. The `0.5` threshold is a fixed diagnostic probability classification, not a deployment threshold; admissions are recorded separately. The current model predicts vacancy of the single rewarded action interval. No 15/30/60-minute *room-arrival forecast* or recovery prediction is present in these frozen outputs. We cannot derive those by shifting future rows into the model, and do not claim them here.

## Historical diagnostic reproduction

The command below reconstructs the room-event aggregate from the authorized local frozen diagnostic archives. It verifies source, model, diagnostic and paired label integrity. This code-only update does not include unpublished diagnostic data or new evaluation results. The historical controller findings already recorded in the PR are unchanged. The archive has temperatures but not interval-specific comfort bounds or causal adaptive recovery-time estimates, so the benchmark cannot claim per-room recovery-deadline success or newly calculated comfort tails from those artifacts.

## Next evaluation: explicit multi-horizon arrival prediction and actionable deadlines

`forecast_eval.py::score_forecast_events` is the new scorer, independent of any predictor and tested with known synthetic fixtures. For each policy decision and room, export these arrays from a **causal** inference path (not simulator labels):

- probability of at least one qualifying room arrival inside `(t,t+H]` for H = 15, 30 and 60 minutes (or longer, selected from FIT recovery requirements); shape T×R per horizon;
- recorded per-room forecast support / eligibility, and per-room adaptive required recovery minutes from the current thermal state, weather and equipment capability; unknown recovery remains unknown, never silently zero;
- immutable model, feature, evaluation-panel and threshold pins. Use whole-building/climate-disjoint FIT/CAL; calibrate threshold and recovery uncertainty on FIT/CAL only. Evaluate fresh held-out scenarios after freezing. Existing archival holdouts are retrospective diagnostics only, never a new threshold source.

Use the same long-vacancy event definition for truth, including room reopening, and run short-vacancy transfer events separately. The scorer matches one contiguous alert spell to at most one arrival within its original horizon. Repeat alerts about the same event are duplicate spells. An unmatched spell with complete follow-up is false; a right-censored spell is not called false. Report unsupported forecast rows, Brier on complete horizons, event recall, misses, late and timely alerts, false/duplicate alert minutes (not actual warm-up minutes), and recovery slack `actual arrival − alert decision time − required recovery`. Flag events whose required recovery exceeds forecast horizon. A warning ten minutes before arrival with 45 minutes required has slack −35 minutes. Censor events without a complete lookback/forecast opportunity. Do not select thresholds on these historical receipts. Report calendar/persistence and native controller on the same factual data; compare actual corrected V71 vs learned on fresh paired closed-loop episodes. Track actual energy/carbon, comfort, and realized changed room service, including false early conditioning. Keep prediction and behavior metrics distinct.

A future offline oracle experiment must inject exact current/rewarded room vacancy only into the fixed vacancy-to-action interface, count action changes, and compare with learned inference on matched state. A separate arrival oracle requires the same explicit recovery trigger in both arms. Current building-wide diagnostic opening head does not drive warm-up. Never use future truth as a deployable feature.

## Reproduction

```
cd Co_Kaggle/g8/other_training/v72/room_arrival_eval
python -m unittest -v test_room_events
python room_events.py --historical-root /path/to/authorized/frozen/prefix-run --out /tmp/room_event_results.json
```

The direct historical run uses authorized local archived diagnostics (their raw bytes are intentionally not in the PR). The CLI writes an aggregate JSON for a user-authorized local evaluation. The generic future scorer requires actual future-arrival and causal recovery outputs, which do not yet exist for V72; tests establish its scoring semantics, not model performance. Canonical corrected V71/V72 remain unchanged. The next step is a fresh per-room time-to-arrival model and independent paired evaluation using this contract.
