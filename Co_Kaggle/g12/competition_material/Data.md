# [Dataset Description](https://www.kaggle.com/competitions/generalist-gaming-agent/data)

Generalist Gaming Agent is an interactive, real-time benchmark designed to measure an AI agent's ability to play games it has never seen. Unlike static benchmarks that wait for a model's answer, games keep running while the agent thinks, testing visual understanding, exploration, learning the rules, and real-time control. This dataset contains the evaluation harness, the four sample games, and a starter template for your agent.

## Games (Environments)

32 games across 10 genres, each played for 10 minutes of game time. The dataset ships four sample games, the only games whose `game_id`, `title` and `genre` reach the agent. The other 28 are never distributed: your agent sees only their pixels and a brief of the objective and controls.

## Observation

`obs.image` is a JPEG of the current frame at the game's viewport size, so its pixels are the action coordinates. `obs.frames` holds the frames since the previous decision point, and `obs.history` up to 8 full-size earlier ones since your previous observation, evenly spread when there are more. `obs.info` carries the brief (`description`, `controls`), `remaining_s`, `width` and `height`; `obs.last_action` how your previous reply went, including why it was refused. `gga/protocol.py` documents every field.

## Actions

`step()` returns `Action(tool=..., params={...})` with one of 11 tools; `tools` carries their JSON schemas, bounded to the viewport.

| Tool | Effect |
| --- | --- |
| `click`, `move`, `drag`, `scroll` | mouse at `(x, y)` |
| `press_key`, `hold_keys`, `key_down`, `key_up` | keyboard |
| `wait` | replace the running inputs, then idle for `duration_ms` |
| `sequence` | a timed program of up to 200 steps that runs while you think |
| `skip` | change nothing |

Keys are printable characters or names such as `ArrowLeft`, `Space` and `Enter` (`gga.protocol.NAMED_KEYS`). A refused action changes nothing, and its reason arrives in the next `obs.last_action`.

## Timing

The game does not wait for your agent. It runs at 20 frames per second with a decision point every 4 frames (200 ms). A reply takes effect at the first decision point after it arrives, and your next observation shows that point; a slow reply lands later but is never dropped. Every reply except `skip` replaces what is left of the running inputs (a `press_key` hold it cuts short is released), so reply `skip` to let them play on while you think.

## Scoring

Each game measures progress in its own terms (points, money, levels reached, ...). That value is mapped to `[0, 1]` between a floor, where doing nothing scores 0, and a human baseline, which scores 1.

## Leaderboard

All 32 games run in every submission. The public leaderboard score is the unweighted arithmetic mean over 16 of them, including the four sample games. The private leaderboard score is the unweighted arithmetic mean over the other 16, and it decides the final ranking. Only public scores are visible during the competition. Your final rank uses the better private score of your (up to two) selected final submissions.

## Run-to-Run Variation

The games themselves are repeatable: the same actions at the same moments give the same score. Variation comes from the agent. If its model samples its replies, or its reply time changes from run to run, the same notebook submitted again typically moves by 0.001 to 0.01. An agent that always gives the same reply, after the same delay, scores the same on every run.

## Your Agent

Start with one of the two starter notebooks in the Code tab. One uses an LLM-based agent and the other uses a decision model. Either one gives you a working baseline to improve. Your submission writes `/kaggle/working/agent.py`, which defines an `Agent` class, then starts the inference server (see Submission):

```python
from gga.protocol import Action, Observation, ToolSpec


class Agent:
    def __init__(self):
        ...  # load your model here (runs once, before game 1)

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        return Action(tool="click", params={"x": 320, "y": 240})
```

One instance plays all 32 games back to back: when `obs.elapsed_s` drops back near 0, a new game has started, so reset per-game state then.

## Time Limits

- **Startup:** everything before the server listens (installs, a model server, `Agent.__init__`) must fit in 15 minutes.
- **Decision:** each decision must return within 90 s, or that game ends with its best score so far.
- **Errors:** an exception in `step()` or an unusable reply plays `skip`.

## Testing Locally

Local runs report no score. With Python 3.11 or newer, run `pip install playwright==1.60.0 pillow` and `playwright install chromium`, then from the dataset root:

```bash
GGA_HEADLESS=1 python -m gga.game --game off_line --agent path/to/agent.py --minutes 1
```

## Submission

- Attach the competition dataset and any model weights or wheels you need. Notebooks run without internet.
- Start your model server (vLLM, llama.cpp, ...) in the background on localhost, if you use one. It counts toward the 15-minute startup.
- Write your agent with `%%writefile /kaggle/working/agent.py`.
- Serve it in the last cell, unconditionally:

```python
from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

server = GGAInferenceServer()
server.run()
```

In the competition rerun this plays all 32 games. In your own run it writes a placeholder `submission.parquet`, which the Submit button requires; it is never scored. If you do guard the call with `KAGGLE_IS_COMPETITION_RERUN`, call `server.run_local_gateway()` in the other branch.

Save & Run All, then click **Submit to Competition** in the notebook's version viewer. After you submit, it takes about 6 hours for your score to appear on the leaderboard, because Kaggle then reruns the notebook against all 32 games.

## Files

| Path | What it is |
| --- | --- |
| `gga/` | The harness: the agent interface (`gga.protocol`) and local play (`gga.game`) |
| `kaggle_evaluation/` | The inference server your notebook starts to submit |
| `assets/` | The four sample games |
| `kit/` | Offline installs for a notebook: Playwright with Chromium and the system packages it needs (to play a sample game inside the notebook), and compressed-tensors (to load 4-bit weights) |
