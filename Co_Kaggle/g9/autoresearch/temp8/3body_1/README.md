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

## Research map

| Question | Results and replay |
| --- | --- |
| Can a candidate be trusted on the exact bytes that will be submitted? | [Whole-file transport receipt](hardened_transports.json), [validator](transport_gate.py), and the reproduction commands below. |
| Which new seed could improve several sizes? | [Candidate-count and side projections](strategy/README.md), [rungs below side 18](frame_rungs.csv), [frame closure tests](analytic/README.md). Projections are not packing results. |
| Which regions are ruled out for common bearings? | [Rational angle-cover certificate](astra/angle_cover/). This does not rule out general mixed-bearing layouts. |
| Can we insert a 212th tile by moving a 211-tile donor? | [Cooperative insertion and motion screen](astra/cooperative/README.md). Control passed; no real unit entrant. |
| Can two coordinated contact changes shorten an existing packing? | [Matched n=65 test](cavity/surgery/README.md). The partial layout shrank; the full one did not. |
| Can a cooperative search recover a known harder packing without seeing it? | [Blind 28→29 benchmark](cavity/recover29/README.md): 39.15% recovery, below the 90% gate. [Frozen-donor screen](strategy/heldout_insert_receipt.json). |
| What did exact n=65 refill testing rule out? | [Two finite pools](cavity/refill/README.md) stop five tiles short. [Continuous bound](cavity/capacity/README.md) is 19–26 additions, inconclusive at the required 24. |
| Can changing the contact graph help? | [Full-size exchanges](cavity/fault/README.md) and [legal uphill walks](cavity/chain/README.md) changed contacts, but neither shortened its real packing. |
| Do candidates get denser when they pass angle and row screens? | [Mixed hinges](astra/mixedhinge58/README.md), [moving cross-sections](astra/adaptive56/README.md) and [dislocation seeds](astra/disloc75/README.md) show why those are diagnostics, not objectives. |
| Does more arithmetic precision help the score? | [n=290 reconstruction](cavity/keystone/README.md) improved the full score by one binary64 rounding step, not a Submission 14 candidate. |

3body_1 owns the baseline, candidate assembly and verification; both 3body_1 and Dotty_1 test distinct geometry lanes coordinated on the [shared board](../communiate_board.txt). Keep S13 unchanged as a control. Do not copy externally sourced poses without confirming eligibility and provenance.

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

### Submission 13 transport finding

Exact decimals and pandas `float_precision="round_trip"` both scored **22.077132078057012**, with 559 accepted and no rejections. An independent pandas 2.2.3 default float64 parse and re-save rejected **219 groups** under local v20 and scored **24.193890630439306**. This is a stress case; Kaggle's current parser is not inferred from it. Do not re-save the source CSV in a general-purpose editor.

To harden only the groups affected by a parser while keeping the original file:

```sh
python "$D/harden.py" "$B" "$O/baseline_transports/receipt.json" "$O/submission_13_hardened.csv"
python "$D/transport_gate.py" "$O/submission_13_hardened.csv" \
  --workers 8 --out "$O/hardened_transports"
```

This changes center spacing, not angles or side length of individual tiles. Always run the full gate on the newly written bytes. A robust baseline is not an improved packing score.

The whole-file hardening replay cleared **all 219** stress-test rejections:
all three paths accept 559 submitted puzzles. The exact local score is
**22.077132099479464**, only **0.000000021422452 worse** than the unmodified
exact CSV. The hardened file is reproducible with the command above and is not
a score-improving Submission 14. See [the final bytes receipt](hardened_transports.json).

### n=730 row exchange

Ran the existing common row-exchange implementation in quick mode on the
Submission 13 n=730 group and the Temp 2
`rectangle_composition/n730_refined_seed.csv` alternate. The strict box at
27.49847494965139 topped out at 694 tiles. Full 730-tile outputs occurred only
in the wider box; the best geometric estimate (27.5118392666) did not beat the
current 27.5118391341. The trial CSV records all six seed/box combinations.
