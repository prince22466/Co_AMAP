# Temp 8: Submission 14 validation

**Target:** below 22.04 on Kaggle. This branch is a research checkpoint, not a Submission 14 result.

| Check | Result |
| --- | --- |
| Submission 13, exact CSV, pinned v20 | 22.077132078057012; 559 accepted, 441 omitted by design, zero rejected |
| Required improvement from exact baseline | More than 0.037132078057 |
| Match the top 10 archived per-size targets | Only 0.00487118 theoretical gain |
| Match all lower sides in the archived snapshot | About 0.049108 theoretical gain. The existing greedy border-lift model needs 143 seed targets to cross 22.04. Those are reported side lengths, not verified packings. |
| Crop larger incumbents at adjacent sizes | Zero improving offers across all 559 submitted donors (previous 64 sizes each). |
| Rigid rotation of each incumbent | Zero improvements above the 1e-8 side screen across 559 submitted groups. |

## Coordination

- 3body_1: baseline, verification, candidate assembly, and the two completed checks above.
- Dotty_1: independent constructive geometry and per-size offers.
- The top projected family seed is n=730, with up to 0.00135508 total estimated gain across five sizes **if** its reported target is reproduced. That alone would not meet the overall goal.
- Retain the best unmodified CSV as a control. Do not copy externally sourced poses without confirming eligibility/provenance.

## Reproduce from Co_Kaggle/g9

Set `PYTHONPATH=.` before running the temp8 scripts. Use the existing common dependencies and official notebook; no changes to common code.

```sh
export PYTHONPATH=.
D=autoresearch/temp8/3body_1
B=submissions/submission_13.csv
O=autoresearch/temp8/work
mkdir -p "$O"
python -m autoresearch.common.score_official "$B" --workers 6 --output-dir "$O/baseline"
python "$D/transport_gate.py" "$B" --workers 6 --out "$O/baseline_transports"

g++ -O3 -std=c++17 "$D/crop_scan.cpp" -o "$O/crop_scan"
python "$D/test_crop_scan.py" "$O/crop_scan"
python "$D/crop_probe.py" "$B" "$O/crop_scan" "$O/crop"
python "$D/rotation_probe.py" "$B" "$O/rotation"
```

With a licensed and attributed per-size offer CSV:

```sh
python "$D/assemble.py" "$B" "$O/baseline/result.json" \
  "$O/baseline/submission_details.csv" "$O/candidate" "$O/offers.csv"
python "$D/transport_gate.py" "$O/candidate/submission_14.csv" \
  --workers 6 --target 22.04 --out "$O/candidate_transports"
```

The assembler checks complete groups and keeps only those beating the corresponding baseline side in all three parser paths. It preserves untouched coordinate text and does not create a submission file when no offer improves. The separate gate scores all 1,000 puzzle outcomes on identical submitted IDs for the exact CSV and both pandas float64 serialization paths. It fails on new rejections or a missed target. This reduces the risk from the earlier n=367 parse mismatch; it does not independently reproduce Kaggle's ingestion path or prove an official leaderboard result.
