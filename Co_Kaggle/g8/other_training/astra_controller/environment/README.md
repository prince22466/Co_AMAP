# Astra vs V76: closed-loop controller research environment

One 30-day public scenario, 8,640 sequential simulation steps. Each decision is one building-wide command vector (not one command per room). No fixed five-second wait. The simulator advances only after a valid command for the outstanding step.

```
Physical simulator → public V76 input interface → Astra
         ↑                                      ↓
         └─ valid normalized action ← strict native command validator
                ↓
             append-only command and outcome logs → V76 comparison
```

Astra receives the same underlying readings and static public building metadata available to V76. The bridge provides both the original normalized sensor vector and readable native units using the exact observation normalization constants; public geometry is preserved losslessly in a separate compressed NPZ rather than forcing millions of JSON characters into the model context.  Previous submitted actuator values are Astra's own actions. It sees neither V76 decisions nor hidden room occupancy nor future measurements. The original interface and model tools are called tool_suit_1; the later optional advisory package is [tool_suit_2](../tool_suit_2/README.md), not used by experiment_1. Astra mode **cannot** expose loss during inference because V76's competition interface does not expose rewards; all reward components are independently logged. The runner rejects `--mode astra --reward-feedback` before starting. Optional reward feedback is non-Astra research only; such archives are not eligible for tool_suit_2. We use the same local official evaluator normalization behavior as the published V76 runtime test; the actual building occupancy normalization constant is recorded. No Kaggle submission.

## Files
- [Controller instructions](../tool_suit_1/CONTROLLER.md): instructions given to Astra, exact action types, legal ranges, physics and loss.
- [Loss formula](../tool_suit_1/LOSS.md): exact official reward/loss equations, occupancy-weighted discomfort, tariff/carbon normalization and equipment energy drivers.
- protocol.py: schema from simulator metadata and actuator config, native decoding and strict validator.
- submit_command.py: canonical model-side command validation and atomic no-overwrite publication; [tool_suit_1/submit_command.py](../tool_suit_1/submit_command.py) is its model-facing CLI.
- run.py: original simulator runner. `describe` creates the contract and first reading without a controller step; `baseline` runs exact frozen optimized V76; `astra` waits for one validated model command per step.
- history.py: public append-only causal history and query helper (also exposed via [tool_suit_1/history.py](../tool_suit_1/history.py)); current reading, actually submitted action, optional comment and next observed state are available for completed steps only.
- scoring_record.py: evaluator-only power by device, raw electricity/gas cost/carbon and per-room true average occupancy/temperature deviation. Do not expose it to Astra.
- compare.py: matched run comparison. Reports mean energy, carbon and discomfort, total loss, worst occupied-room excursion. Rejects incompatible seeds, case, observation feedback or incomplete episodes; research prefixes must be labeled explicitly.
- test_protocol.py: transport, input decoding, guardrails and comparison tests.

## Start with environment inspection

From this directory with the official pinned simulator dependencies (the organizer's starter kit Python 3.12 environment) installed, point to a complete repository checkout and frozen V76 artifact. Use current authorized compute budget for simulator runs. Default scenario is building 4 / Atlanta 5, seed 184271, the same full episode used for the V76 runtime benchmark.

```sh
python -m unittest -v test_protocol
python run.py --mode describe --repo /path/to/Co_AMAP --out /tmp/describe --wall-minutes 2
```

`describe` runs initialization/reset only, zero controlled steps. Inspect `agent_io/contract.json` and `agent_io/readings/00000.json`. All command indices, native ranges, and observation transforms are from this simulator's metadata. Other than available labels/normalization, no hidden runtime simulator state is provided.

## Full experiment (only after approving runtime/model access)

Select an independent output directory for each arm. Measure actual model decision latency with a short pilot before choosing a whole-episode budget. At one second/model reply the inference portion alone is 2.4 hours; 5 seconds is 12 hours, but no such delay is enforced. At least 8,640 model decisions are needed for a direct step-by-step Astra comparison.

```sh
python run.py --mode baseline --repo /path/to/Co_AMAP --notebook '/path/to/submission-nb - Version 76.ipynb' --out /tmp/v76-baseline --wall-minutes AUTHORIZED_MINUTES
python run.py --mode astra --model-id EXACT_VERIFIED_ASTRA_MODEL --reasoning-effort SELECTED_EFFORT --repo /path/to/Co_AMAP --out /tmp/astra-episode --wall-minutes AUTHORIZED_MINUTES --response-timeout 120
```

The V76 comparator is pinned by exact notebook SHA-256 d57a4d15f30376e8aeb1dd1f4298648ecae141ee5722d60984c283f2e2af252f, PR #313 head f880a433. Don't silently rerun a different V76.

The independent live Astra agent consumes only the [tool_suit_1 instructions](../tool_suit_1/CONTROLLER.md), [loss formula](../tool_suit_1/LOSS.md) and the model-facing `agent_io` directory. The controller may invoke the model-facing CLI wrappers in tool_suit_1; evaluator programs stay outside its data access. It reads `contract.json` once; every response may carry a brief optional `comment` of up to 500 characters (never used as a control input). Every response must echo the fresh request_id as well as the run ID and step, preventing actions from being pre-submitted or reused. When `readings/00000.json` appears, it generates its decision, writes to a temporary file and uses `python submit_command.py --agent-io PATH --step 0 --response TEMPFILE`. The client validates schema and bounds before atomically creating `commands/00000.json`. This lets the model correct malformed output without advancing physics. Repeat sequentially. This is a model-agnostic IPC bridge, not an API credential or proof an Astra model backend is connected. The controller agent needs to be connected via an authenticated model runtime; record its exact model, reasoning level and actual number of generated responses. No automatic CLI relaunch or hidden model substitution. Do not give the model evaluator/trace directory or permission to look up V76 or hidden scenario state. Use an isolated model client that passes only the contract, current request and causal memory for the strongest fairness guarantee.

`commands.jsonl` persists the proposed parts, native and exact normalized commands **before** dispatch. `trace.jsonl` adds observed step rewards and component losses after dispatch. Every model request and response is retained separately in `agent_io`. A separate public causal history file is committed only after each completed physical step and its index advances atomically. It contains the before-reading reference, actual normalized and native command, comment, next readings and clock. The model may read all completed history without accessing private evaluator data. The previous action remains in the current request. A missing, invalid, foreign, or timed-out model command stops the episode; no V76 or heuristic fallback. This prevents a hybrid score from being mislabeled as Astra alone. `summary.json` identifies completion, timing, normalization, loss and peak excursion. A partial run cannot be compared as a full run. If stopped, retain logs. This original runner has no serialized physics checkpoint or automatic live-resume implementation. The later experiment_1 continuations used separately managed deterministic exact replay, documented in their receipts.

```sh
python compare.py /tmp/v76-baseline/summary.json /tmp/astra-episode/summary.json
```

Compare action timelines and loss components as well as mean loss, especially first arrivals, heating/cooling transitions and hours where one controller consumes energy while the other coasts. Because they follow different state trajectories, a same-timestamp command difference is not itself proof of a better action; re-test interesting choices from matched physical states in follow-up experiments. A single public development scenario does not establish hidden-set generalization.

## Environment verification

The final code was initialized against the actual Atlanta 5 public scenario. It produced 472 readings per step, 6 AHUs, 54 controlled rooms, 128 continuous and 7 discrete command slots, and a lossless geometry file. The actual first frame, response schema and metadata contract are in examples/atlanta5 (not future data). The initial describe-only reset succeeded with zero controller actions. Eight protocol/transport/schema/comparison/history tests passed in the original engineering verification. The subsequent review added a loss-blind runner regression and strengthened the causal history and publisher regressions (nine tests now pass). A three-step physical integration check replayed exact V76 commands through the independent file bridge in bridge-test mode: all three normalized action vectors, next normalized observations, rewards and evaluator-only scoring diagnostics matched exactly; zero fallback. This is a scripted test, not Astra performance. See examples/atlanta5/review_receipt.json; the example contract uses the 3-step bridge-test run and its first actual reading. This was the original engineering verification, not a score claim. The subsequent [experiment_1](../experiment_1/README.md) verified a real model connection on a 4,109-step partial episode, not a completed 8,640-step run.

### Reproduce the tiny closed-loop engineering check

```sh
python smoke_replay.py --repo /path/to/Co_AMAP --notebook '/path/to/submission-nb - Version 76.ipynb' --out /tmp/bridge-smoke
```

This runs only three V76 baseline steps and then replays those same native commands through the independent file bridge. It requires the official simulator dependencies, a fresh output directory and permission to use local compute. The replay is explicitly `bridge-test` (maximum 12 steps) rather than `astra`; it cannot produce an eligible Astra comparison. No artificial wall-time delay. The external model client must pass only the provided instructions plus public contract, schema, geometry, readings and its own causal memory; the filesystem bridge is not a trusted security isolation boundary by itself.

A separate **one-step legal midpoint-command** test used the model-side publisher, confirmed nonzero electricity and gas use plus carbon, and reconciled actual reward with all three normalized components (see nonzero_cost_receipt.json). It is deliberately an engineering test, not a policy quality result. A synthetic occupied two-room check through the official reward function confirmed D=0.08 and weighted comfort loss=0.048 (see occupied_formula_receipt.json). Reproduce with `python smoke_nonzero.py --repo /path/to/Co_AMAP --out /tmp/bridge-nonzero` and `python check_occupied_score.py` with the organizer's simulator package on PYTHONPATH.

## Inspect the causal action log

Astra does not have to memorize all 8,640 steps in its active context. It may read the entire public history on demand, while keeping only recent or relevant history in context. The same records persist after the run for human inspection:

```sh
python history.py --agent-io /tmp/astra-episode/agent_io --last 3
python history.py --agent-io /tmp/astra-episode/agent_io --steps 0 288 576
python history.py --agent-io /tmp/astra-episode/agent_io --same-time 5
```

The last command retrieves up to five prior days at the same simulated 288-step offset relative to the outstanding decision; check decoded clock values if clocks shift. The helper will reject a step that is not yet complete. It never gives data from a future state or issues an action. Comments are optional short decision explanations, preserved as text only and never fed to the physical simulator. `commands.jsonl` and `trace.jsonl` are evaluator logs; the model gets only the released `agent_io` files. User and evaluator can later inspect all commands and comments with actual loss outcomes. The example history (`examples/atlanta5/history_example.json`) is scripted engineering data, not Astra-generated; it contains the first completed step from the three-step replay.
