# Bubble Shooter Bot

Plays https://www.bubbleshooter.com/ automatically using Playwright and Pillow. It reads the game canvas from screenshots, simulates each possible shot (including wall bounces), and clicks the best one. When the game ends it stops and prints a status report.

## Requirements

- Python 3.12+
- Brave browser (or another Chromium-based browser, see [Configuration](#configuration))
- [uv](https://docs.astral.sh/uv/) package manager

## 1. Install the package manager (uv)

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Alternative, with pip:

```bash
python -m pip install uv
```

Check the install (use `python -m uv --version` if you installed with pip):

```bash
uv --version
```

## 2. Create the virtual environment and install dependencies

From the project folder:

```bash
uv venv
uv sync
```

`uv venv` creates `.venv/`. `uv sync` installs `playwright`, `pillow` and `python-dotenv` from `pyproject.toml` / `uv.lock`.

Activate it if you want to run commands without `uv run`:

```powershell
.venv\Scripts\activate
```

```bash
source .venv/bin/activate
```

## 3. Configure

Copy the example settings file:

```bash
cp .env.example .env
```

On Windows PowerShell: `Copy-Item .env.example .env`.

## Configuration

All settings are optional; anything missing from `.env` falls back to the defaults listed in `.env.example`.

| Group | Variables |
| --- | --- |
| Browser | `BROWSER_PATH`, `GAME_URL`, `VIEWPORT_WIDTH`, `VIEWPORT_HEIGHT`, `CANVAS_TIMEOUT_MS`, `BLOCK_ADS`, `USER_DATA_DIR`, `KEEP_OPEN` |
| Pacing (how human the aiming looks) | `AIM_SPEED_PX_S`, `AIM_MIN_S`, `AIM_MAX_S`, `SHOT_WAIT_S`, `WAYPOINT_COUNT_WEIGHTS`, `HUMAN_AIM`, `ADAPTIVE_WAIT` |
| Strategy weights | `DROP_WEIGHT`, `DEPTH_WEIGHT`, `MISS_BASE`, `FRIEND_WEIGHT`, `GROWTH_PENALTY`, `PRESSURE_ROW`, `FRONT_WEIGHT`, `COLOR_WIPE_PENALTY`, `WIPE_FREE_BUBBLES` |
| Run limits and output | `MAX_PLAY_MINUTES`, `MAX_SHOTS` (0 = unlimited), `SCREENSHOT_DIR` |
| Decider | `DECIDER` (`rule` or `model`), `MODEL_NAME`, `MODEL_URL`, `MODEL_TIMEOUT_S`, `MODEL_WARMUP_S`, `DECISION_LOG_DIR` |

The bot does not log in to the site.

## 4. Run

```bash
uv run python main.py
```

A browser window opens and the bot starts shooting. Press `Ctrl+C` to stop.

The bot also stops by itself at game over (the browser window stays open until you close it; set `KEEP_OPEN=false` to close it automatically), then prints shots fired, play time and the path of the final screenshot (saved in `screens/`, which shows the score).

## Model decider (optional)

By default every shot is picked by the built-in rule in `strategy.py`. With `--decider model` a local language model from the Hugging Face Hub picks the shot instead.

How it works: the code still reads the board and simulates every reachable landing cell. The model receives the board as text plus the four best reachable cells by the rule's score (`CANDIDATES_SHOWN` in `decider.py`, the same four the training data is labelled on) with what each one does (pop, drop, join), and answers with JSON `{"row": r, "col": c}`. The code checks the answer and computes the aim angle. If the answer is not valid JSON, names a cell outside those four, takes longer than `MODEL_TIMEOUT_S` (3 s), or the server is down, the rule's shot is used for that turn.

Setup (once):

1. Install [LM Studio](https://lmstudio.ai/). It provides the `lms` command and a local server; no extra Python packages are needed.
2. Download the model, [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache-2.0, about 2.4 GB as a 4-bit GGUF, about 4 GB of GPU memory):

```bash
lms get "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF" --gguf -y
```

3. Start the server:

```bash
lms server start
```

4. Check the model's identifier with `lms ls` and put it in `.env` as `MODEL_NAME` if it differs from the default.

Run:

```bash
uv run python main.py --decider model
```

`DECIDER=model` in `.env` does the same; the flag wins over `.env`. Any server that speaks the OpenAI chat API with JSON-schema output works (Ollama, llama.cpp `llama-server`): point `MODEL_URL` at it. Use `127.0.0.1` rather than `localhost` in the address: on Windows the name lookup added about 2 s to every request.

Each shot line then ends with `decider=model latency=412ms agrees_with_rule=False`, or `decider=rule ... fallback='timeout'` when the rule took over. The final status adds the number of calls, fallback rate, mean and p95 latency. One JSON line per decision goes to `logs/decisions_*.jsonl`.

Compare the two deciders on identical simulated games:

```bash
uv run python -m bubbleshooter.sim --games 12 --max-shots 400
uv run python -m bubbleshooter.sim --games 12 --max-shots 400 --decider model
```

## Game rules (read from the game's script)

Source: `https://cdn.bubbleshooter.com/games/bubbleshooter-game/game.min.js`.

- **Pushes are driven by misses.** A shot that pops fewer than 3 bubbles costs one "life" (the silver balls). Pops do not restore lives. With no lives left, the next miss pushes new rows. After each push the life allowance shrinks: 5, 4, 3, 2, 1, then resets to (colours on the board - 1), so pushes come after 6, 5, 4, 3, 2 misses and the cycle repeats.
- **Rows per push = 1 + number of colours that are no longer on the board.** Wiping out a colour makes every later push bigger (2, 3, 4, 5 rows) and the life cycle shorter. New shooter colours are only drawn from colours still on the board.
- **Loss:** a bubble in row 15 or lower (below y = 470) ends the game.
- **Win:** the board has no bubbles (checked once a second). The dialog shows bonus = score, total = 2 x score.
- **After the dialog:** OK (or Restart) resets the score to 0 and builds a fresh 9-row board; the game then starts over.

## Simulator (headless, for strategy experiments)

`bubbleshooter/sim/` re-implements the game's rules (see above) without a browser, so strategies can be compared over many games in minutes. It feeds the real `strategy.choose_target` with the same data `vision` produces, so any strategy change is tested as-is.

```bash
uv run python -m bubbleshooter.sim --games 64 --workers 16
uv run python -m bubbleshooter.sim --games 64 --set FRONT_WEIGHT=0,DROP_WEIGHT=5
uv run python -m bubbleshooter.sim --games 64 --compare FRONT_WEIGHT=0 FRONT_WEIGHT=4
uv run pytest
```

- `--set` / `--compare` take any `StrategyWeights` field (names as in `.env`). `--compare` runs both variants on the same seeds and prints how many games the second lasted longer.
- Per-game CSVs go to `sim_results/` (git-ignored). Each seed is a reproducible game.
- Speed: about 25 ms per shot per core (the strategy dominates); 16 games of ~800 shots take under a minute on 16 workers.
- Calibration against real runs (64 games, 1500-shot cap, defaults): pop rate 0.651 (real 0.65-0.72), a row pushed every 11.0 shots (real ~10-11), "predicted pop vs actual pop" mismatch 7.7% (real 5.6%), 0.74 losses per 1000 shots, no ignored clicks. Exact clicks (`--jitter 0`) gave 0.674 / 11.6 / 5.5% and 0.52 losses per 1000 shots before the strategy's aim range was cut to 15-165 degrees.
- Shots are fired as the real bot fires them: every click moves by up to `--jitter` pixels (default 5, `bot.JITTER_PX`; `--jitter 0` for exact clicks), and a click outside the game's clickable rectangle (x 25-585, y 25-505 in game coordinates) fires nothing (`--any-click` turns this off). 8 ignored clicks in a row end the game as `stuck`, which `loss_per_1000` counts as a loss, as it would stop the real bot.
- A push that moves any bubble to row 15 loses at once, even a bubble that is left hanging and would drop, as `addOneRow` checks before `markHangingClusters`.
- Not modelled: animation timing. The game tests the ceiling and the collisions in the order of its internal bubble array, but that order cannot change a landing: the newest array entry is the bubble waiting in the queue, except right after a push, and then row 0 is full and the ceiling cannot be reached.

## Training the decider (RL on teacher values)

`bubbleshooter/train/` fine-tunes the model with LoRA on schema-2 teacher datasets (`sim/dataset.py`). Every record holds the rollouts of all four shortlisted cells, so each position is a full-information bandit: the value of every answer is known, and no sampling or simulator is needed during training. Needs a CUDA GPU (about 16-24 GB for Qwen3-4B in bf16; add `--grad-checkpointing` if memory is short) and `uv sync --group train`.

- `python -m bubbleshooter.train.bandit`: the main option. A softmax over the log-probabilities of the four JSON answers is the policy; the loss maximises its expected advantage (the teacher value minus the mean, in units of the rollouts' standard error), with a KL term to the starting model and a term that keeps probability on the four valid answers. Positions whose candidates are all within `--min-z` SE of each other are dropped as noise. Games are split into train and holdout by seed; the log reports holdout accuracy against the teacher, agreement with the rule and mean regret (teacher value lost), next to the rule's own numbers.
- `python -m bubbleshooter.train.dpo`: DPO on (best, clearly worse) pairs, `--dry-run` only counts them.
- `python -m bubbleshooter.sim.dagger`: the trained model (served at `MODEL_URL`) plays, the teacher labels the positions it reaches; train again on teacher + dagger files.

```bash
uv run --group train python -m bubbleshooter.train.bandit --data "datasets/teacher_v2_*.jsonl" --out runs/bandit_v1 --merge-out runs/bandit_v1/merged
uv run --group fast python -m bubbleshooter.sim.dagger --games 8 --seed-start 5001 --out datasets/dagger_r1_s5001-5008.jsonl
uv run --group train python -m bubbleshooter.train.bandit --data "datasets/*.jsonl" --init-adapter runs/bandit_v1/adapter --out runs/bandit_v2
```

`--init-adapter` starts from an existing LoRA (for example an SFT run) and makes it the KL reference. The merged model is converted to GGUF (llama.cpp `convert_hf_to_gguf.py`) to serve it in LM Studio.

## Inspect what the bot sees

Print the detected grid, shooter color and chosen shot for a saved canvas screenshot:

```bash
uv run python -m tools.inspect_frame path/to/screenshot.png
```

## Project layout

```
main.py                  entry point
bubbleshooter/
  config.py              settings from .env
  layout.py              pixel geometry of the game canvas
  vision.py              screenshot to shooter color and grid bubbles
  strategy.py            shot simulation and target choice
  decider.py             rule and model deciders, fallback, decision log
  bot.py                 jittered click
  browser.py             browser launch, screenshots, clicks, page recovery
  game.py                game loop, game-over detection, status report
  sim/                   headless game engine and batch runner
  train/                 decider fine-tuning (offline bandit, DPO)
tests/                   engine unit tests
tools/inspect_frame.py   debugging helper
```

## Notes

- The pixel coordinates in `layout.py` are calibrated to this game's 750x562 canvas.
- The page can crash after several minutes; the bot reopens it, which starts a new game.
- Playwright's bundled Chromium failed to start on the development machine, which is why the bot launches an installed browser via `BROWSER_PATH`.
