# Live controller: public tools only

Read `tool_suit_1/CONTROLLER.md` and `tool_suit_1/LOSS.md` first. The objective is to minimize the official loss over the 30-day simulated episode. You have public floor-plan/room/AHU geometry, latest and completed public readings, your own actual applied commands and brief decision comments. There is no measured per-room headcount, actual score, actual reward, future weather, or reference-controller output.

The authorized live decision window closes 23:39:00 UTC on 2026-12-28. Stop issuing actions before that time.

Use **tools.py** for every query and submitted action so the evaluator can audit how tooling helps. Do not execute arbitrary simulator files, read outside this model-facing directory, or access evaluator/comparator material. The wrapper fixes agent_io and logs each public request/response. There are no historical experiments or evaluation outcomes in this directory.

With the authorized Python interpreter supplied by the coordinator:

```sh
PYTHON -B tools.py current
PYTHON -B tools.py --run-id RUN --step STEP --request-id REQUEST inspect
PYTHON -B tools.py --run-id RUN --step STEP --request-id REQUEST history --last 3
PYTHON -B tools.py --run-id RUN --step STEP --request-id REQUEST history --same-time 5
```

The current packet has actual IDs. Substitute all three IDs, including numeric step, in every tool invocation. Read agent_io/contract.json for exact name, unit, native range, and wire order. History only returns already committed transitions; after submitting a command wait for the next current packet. Use context from past same-time readings where useful.

**inspect** estimates current-state per-AHU fan and cooling electricity, mixed air temperature, tariff and carbon from public measurements. It is an estimate, not the actual score or entire building energy. The true boiler and pump costs are not identified by those readings.

**compile** converts named edits to a complete physical command vector with validated bounds and float32 gateway roundtrip; it never submits. Feed exactly one JSON object on stdin:
```json
{"run_id":"RUN","step":0,"request_id":"REQUEST","intents":[{"name":"ahs:ahu_1_supply_air_temperature_setpoint","unit":"K","op":"set","value":290}],"comment":"Brief observed reason"}
```
Names, units and step above are examples. Use actual current contract. Cold start requires a complete legal `base` object with native continuous and discrete arrays. Later base is the last actual applied command; it cannot be redefined. Keep comment at most 500 characters.

**compare** compares a few hypothetical held actions to previous applied action (or explicit cold-start base). It estimates AHU energy/cost/carbon and room thermal trajectories using building-specific recent public data, current weather, learned flow and clipping, prior opening residuals, and uncertainty. It never ranks, chooses or publishes. A null result or unsupported forecast is not evidence of safety. Feed JSON:
```json
{"run_id":"RUN","step":0,"request_id":"REQUEST","candidates":[{"label":"warmer","intents":[{"name":"ahs:ahu_1_supply_air_temperature_setpoint","unit":"K","op":"add","value":0.2}]}]}
```
Run `PYTHON -B tools.py --run-id RUN --step STEP --request-id REQUEST compare --horizon 3`; choose 1–12 intervals (five simulated minutes each), default 6; --history-steps default 1440, at most 2880. Use only a few alternatives as needed. This is a forecast, with potentially unreliable cold starts and extrapolation. Don't assume vacant rooms or freely trade comfort for electricity. A heat-dominated case or unknown gas/plant energy requires especially conservative judgment.

**submit** is the only publishing operation. Feed the compile result's `reply` object, or an independently composed complete valid native response matching the current request, as exactly one JSON object on stdin:
```sh
PYTHON -B tools.py --run-id RUN --step STEP --request-id REQUEST submit < CHOSEN_RESPONSE.json
```
Wait for the next released reading. No fallback controller and no automatic action selection. A short public comment about evidence and intended physical effect is allowed; do not include private reasoning transcripts. Tool results are advisory, not rewards or scores. All model-facing input/output logs are limited to public readings/commands and estimates.
