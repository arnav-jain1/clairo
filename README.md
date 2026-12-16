# Immunity

Immunity is a branch of [Clairo](https://github.com/jho925/clairo/tree/7e4289422ac06a5cec29aacdbcbe961fd4ef77ac) that improves openings, evaluating points, and deciding when to search deeper. **Note that this was just a proof of concept to see how neurosymbolic AI would perform in board games with randomness because neruosymbolic AI is what I am interested in. I plan to do a much more comprehensive AI soon.**

Immunity beat Clairo Full 44–21 in 65 games (67.7%) and so far is 10–10 against Qatan Full in 20 games (50.0%).

## Play locally

The browser game, simulator, and all five weight files are included. Use Python 3.11 or newer, CMake 3.20 or newer, and a C++20 compiler. On Windows, install the Visual Studio 2022 C++ build tools. On macOS, use Xcode Command Line Tools.

From the root of this checkout, create a virtual environment with `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell, `.venv\Scripts\activate.bat` in Command Prompt, or `source .venv/bin/activate` on macOS and Linux. Then run:

```sh
python -m pip install --upgrade pip
python -m pip install torch numpy ./simulator
python -m catanbot.web.server --open
```

Open [the local board](http://127.0.0.1:8778/) and choose **Immunity**. The original Clairo Full, Fast, and Instant modes are also available. The server selects CUDA, Apple Silicon, or CPU automatically. A GPU helps most during setup, when Immunity simulates entire openings. Use `--device cpu` to force CPU play.

To run from another directory, install the player into the same environment with `python -m pip install .` and launch `immunity-play --open`. The installed package includes the browser assets and weights. It saves match history in `~/.clairo-immunity/`. Running directly from source keeps history in `data/`.

## How Immunity chooses a move

Immunity keeps Clairo’s base networks frozen and improves it in three ways.

### 1. Which starting positions work well together?

[The opening planner](catanbot/immunity/opening.py) creates and compares 14 plans for the two settlements and their roads. It then tests each plan against the same 128 sets of dice rolls, card draws, and steals for up to 24 turns to figure out which are the best.

The opening score gives 30% weight to the initial board evaluation and 70% to the simulations. A challenger must beat the default plan by more than 0.01 on that scale, which changed the opening in ~40% of games. The player follows a saved move only if the actual board matches the predicted position.

Tested on its own against base Clairo, the opening planner increased win rate by **~2.13 percentage points**.

### 2. How good is the position after a move?

An 11–10 lead can hide a weakness. If Immunity holds Longest Road, the score can easily become 9–12.

[The evaluation code](catanbot/immunity/forecasts.py) counts points from buildings and victory cards separately from Longest Road and Largest Army. It also checks production, legal harbor exchanges, potential road extensions, and played knights. A learned model uses these facts to adjust Clairo’s estimate of who is winning.

Hidden cards matter too. Immunity turns Catan’s rules into symbolic constraints on the neural network’s predictions—using the opponent’s unplayed card count, unaccounted cards, and the 15-point win condition to rule out impossible hidden scores. Suppose the opponent has 13 public points and two unplayed development cards: two hidden victory points would already put them at 15, so in a live game [the card estimator](catanbot/immunity/planning.py) gives that possibility zero weight and updates the probabilities across the remaining legal scores. Across [1,428 Qatan decisions](some_benchmarks/hidden_points.py), these symbolic constraints eliminated **51.2%** of candidate hidden-VP states and improved the Race network’s prediction accuracy from **54.6% to 64.2%**.

[Before search](catanbot/immunity/runtime.py), Immunity removes the opponent’s actual card identities. It uses Clairo’s predictions, the number of cards held, and the cards still unaccounted for to estimate possible hands. The simulator samples hypothetical hands without replacement. A second model adjusts the evaluation for the victory cards in each simulated hand.

Tested on its own against base Clairo, this evaluation and hidden-card inference increased win rate by **~9.6 percentage points**.

### 3. Is this decision worth more search time?

The [forecast model](catanbot/immunity/forecasts.py) estimates how many permanent points each player will gain from buildings and victory cards over the next 12 turns, and whether either player is likely to finish sooner. When a near-term finish looks likely, Immunity allocates a deeper search budget.

[The planner](catanbot/immunity/planning.py) combines that forecast with explicit rules. It expands search when an award disguises a fragile lead—allowing it to weigh extending a road against building a city for a permanent point—and always switches to deeper search once Immunity reaches 12 points or the opponent’s estimated score reaches 12.5. It also gives immediate award claims and key builds a better chance of surviving initial pruning.

| Search budget | Simulations | If the top choices are close | Turns simulated (per player turn) |
| --- | ---: | ---: | ---: |
| Normal | 64 | 80 | 7, up to 8 near the end |
| Deeper | 80 | 112 | 12, up to 16 near the end |

Each simulation plays out one possible future and scores the resulting position. Across 40 sampled decisions, adaptive budgeting used **46.4% less time** than running the deeper budget on every move.

**How often does it search deeper?** Verified with `python some_benchmarks/replay.py --budgets` on CPU, the planner chose the deeper budget on **2,196 of 6,330 decisions (34.7%)** across the 65 Clairo games, and **614 of 1,903 decisions (32.3%)** across the 20 Qatan games (excluding opening placements and forced single-move turns).

Tested on its own against base Clairo, adaptive search increased win rate by **~14.6 percentage points**.

### What was trained?

The three new networks learned from self-play games in which Clairo’s policy played both sides. Together they add **148,479 parameters**. The original Clairo networks were never fine-tuned for Immunity. The [training guide](training/README.md) covers [self-play](training/selfplay.py), [loss functions](training/objectives.py), [training](training/train.py) and [checks for shared boards](training/audit.py).

| Model | Parameters | Question it helps answer |
| --- | ---: | --- |
| [Race](weights/immunity_race.pt) | 64,749 | Is the lead secure, given the economy, possible hidden points, and who might hold each award? |
| [Hand](weights/immunity_hand.pt) | 1,364 | How much does this particular simulated hand change the evaluation? |
| [Forecast](weights/immunity_forecast.pt) | 82,366 | Who is likely to gain lasting points soon, and could the game end in the next 12 turns? |

## Head-to-head results

Each game counts as one win or loss. Boards are played twice, swapping who goes first, except for seven Clairo boards where only one game finished.

| Opponent | Games | Wins | Losses | Win rate |
| --- | ---: | ---: | ---: | ---: |
| Clairo Full | 65 | 44 | 21 | 67.7% |
| Qatan Full | 20 | 10 | 10 | 50.0% |

You can verify the published game logs in [some_benchmarks/](some_benchmarks/) without loading any models by running `python some_benchmarks/replay.py` (pass `--budgets` to recheck the deeper-search rates on CPU or `--seeded` to check deterministic seeded replay).

## Use from Python

```python
import cppanatron as cpp
import torch
from catanbot.immunity import ImmunityPlayer
from catanbot.spaces import COLONIST_1V1

game = cpp.Game(2, seed=42, **COLONIST_1V1)
player = ImmunityPlayer(device="cuda" if torch.cuda.is_available() else "cpu", seed=42)
action, info = player.choose(game)
game.execute(action)
print(action, info["how"])
```

Keep the same player instance for the game so it can reuse opening plans and search buffers.

## Credits and license

Built on [jho925/clairo](https://github.com/jho925/clairo) at `7e42894`. Licensed under [GPL-3.0-or-later](LICENSE).
