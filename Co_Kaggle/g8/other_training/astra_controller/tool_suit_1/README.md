# tool_suit_1: original model-facing tools

This is the original **public** interface for Astra, alongside the separate [simulator environment](../environment/README.md). [experiment_1](../experiment_1/README.md) used only these original tools; later [tool_suit_2](../tool_suit_2/README.md) adds advisory calculations without altering this interface.

## Public model inputs and tools

- [CONTROLLER.md](CONTROLLER.md): instructions, public readings, command schema, causal memory and goal.
- [LOSS.md](LOSS.md): published loss formula and physical costs; actual realized loss is **not** available to the model.
- [history.py](history.py): query last N, explicit steps, or previous same-time days from completed public agent_io history.
- [submit_command.py](submit_command.py): validate the outstanding released step, current request ID, shape, types and bounds and publish one model-selected response atomically. No historical requests, overwrites or fallback.

These two CLI scripts delegate to the canonical byte-identical original implementations in environment. The environment generates contract.json, geometry.npz, response_schema.json, readings, and append-only public history. They are runtime outputs, not fixed inputs checked into this directory. Read only the outstanding request and completed public history; evaluator traces, true room labels, actual loss, and V76 decisions stay private.

Run from the astra_controller directory:

```sh
python tool_suit_1/history.py --agent-io /path/to/agent_io --last 3
python tool_suit_1/history.py --agent-io /path/to/agent_io --same-time 5
python tool_suit_1/submit_command.py --agent-io /path/to/agent_io --step CURRENT_STEP --response CHOSEN_RESPONSE.json
```

The submit command changes the outstanding simulator request only when run with a valid current response. Do not execute it just to inspect a proposed action; tool_suit_2's compile operation provides advisory validation/preview without submission.
