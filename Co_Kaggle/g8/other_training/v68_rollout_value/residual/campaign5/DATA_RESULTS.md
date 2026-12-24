# What survives the next occupied opening?

Large experiment artifacts are stored as checked gzip parts. From the project root, run `python residual/campaign5/unpack_artifacts.py` before using data/model/report links or reproducing the runs. See [artifact manifest](artifacts.json).

Each entry below is a **single changed V68 first action**, with ordinary V68 control on all later steps, not a closed-loop learned controller. The opening return includes the first verified occupied opening on the next simulation date and runs to the predetermined 10:05 endpoint. The evaluation does not stop at the first occupied tick.

## Development persistence audit: selected short winners

Four known positive 50-minute development actions were deliberately chosen, with one matched 50-minute nonwinner per state. Thus the frequency below is **not** an estimate of persistence in random buildings or decision states. For each of these eight actions the original 50-minute native measured totals and causal features were reproduced exactly.

| Fit case | Selected first action | Weighted total Δ at 50m | At 4h | Through next opening | Cumulative weighted Δ: 50m → long |
|---|---|---:|---:|---:|---:|
| Atlanta layout 1 | demand_matched | −10.0985% | −0.1789% | −0.05184% | −0.002027 → −0.000209 |
| Fairbanks layout 2 | coast_off | −3.7620% | −0.4921% | −1.85998% | −0.000210 → −0.017869 |
| Atlanta layout 4 | pulse_cool_0.45 | −6.5574% | −0.1347% | −0.03075% | −0.001500 → −0.000240 |
| Atlanta layout 7 | edge_trim | −0.1248% | −0.0196% | −0.01356% | −0.000163 → −0.000230 |

A negative delta is better. The percentages divide the difference by the incumbent's total weighted loss over **that same window**. A falling percentage can mean genuine offset (about 90% of the layout 1 and 84% of the layout 4 absolute saving disappeared), or mostly a growing denominator (layout 7 absolute saving increased).

All four selected winners still reduced both weighted energy cost and carbon without increasing weighted discomfort through the next occupied opening. Only the Fairbanks action retained at least 0.1% total saving against that longer baseline. It reduced actual electricity and gas by 0.121 and 1.626 kWh, respectively, **but did not preserve all room-level safety statistics**: cold occupied room-steps rose from 39 to 68; worst cold excursion increased from 0.517 to 0.552 K. During the first opening hour, cold room-steps rose from 2 to 3. Weighted discomfort alone is not a sufficient safety guard.

The separate three prospective randomized development states produced six actions. None met the joint sign conditions at the long horizon. That subset cannot establish transferable confidence for an opening action selector. For example, both Fairbanks layout 1 alternatives initially increased total loss but reduced it by the long endpoint; both increased weighted discomfort there. These are measured action-value targets, not a reason to hand-code a city or action-family exception.

## Fresh blind data: short and long qualification disagree

The full panel has 22 exact alternatives in 11 shared states, 3,267 matched control ticks and 3,633 pristine V68 action checks. All 22 branches have measured 50-minute, 4-hour and next-opening returns. There are 14 development and eight blind alternatives. This is a deliberately small pilot, not a population ranking.

Of the eight blind alternatives, one met the material joint criterion at 50 minutes, none at four hours, and two through the next occupied opening. **The short winner is not either of the long winners.** Singapore layout 5's sat_289 reduced short loss 1.974% and met the joint conditions then; by the long endpoint it used 0.010 kWh more electricity than the incumbent and no longer qualified.

| Blind scenario | Long material-joint action in hindsight | Long weighted total Δ | Physical electricity / gas Δ | Occupied room diagnostic |
|---|---|---:|---:|---|
| Known layout 2 / Denver | none | — | — | No sampled action qualifies |
| Unseen layout 5 / Singapore | none | — | — | The short winner loses qualification |
| Unseen layout 8 / Phoenix | pulse_cool_0.45 | −1.12618% | −0.074 / 0.000 kWh | Worst hot excursion −0.144 K, but **2 more hot room-steps** |
| New generated layout 906 / Minneapolis | sync_heat_3.0 | −0.33931% | −0.280 / −0.303 kWh | One fewer cold room-step; worst cold/hot decrease 0.0164/0.0007 K |

Neither long winner qualified at 50 minutes or four hours. Seven of the eight actions reduced long total weighted loss, but only two improved both weighted resource components without more weighted discomfort and passed the materiality cutoff. These hindsight outcomes demonstrate long-horizon headroom in particular tested situations, not a learned transfer result, a template rule, or a recommendation to use those actions in other buildings. See [per-action measured returns and safety differences](data/persistence_summary.json).

## Reproduce the descriptive measurements

After unpacking the exact data, run `python residual/campaign5/describe_persistence.py` from the project directory. The report lists each candidate's normalized long/short deltas, absolute cumulative weighted deltas, electricity/gas differences and separate worst-room/opening-hour statistics. The script does not use or select a model. Each investigated alternative shares its state's incumbent continuation; do not sum overlapping windows, or interpret alternate branches as independently realized episodes.
