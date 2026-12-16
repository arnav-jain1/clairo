# Train Immunity

Run these commands from the repository root after installing PyTorch, NumPy and the [simulator](../simulator). The two Clairo networks stay frozen throughout.

```sh
python -m training.audit
python -m training.selfplay --out data/selfplay
python -m training.audit --data data/selfplay
python -m training.train --data data/selfplay --out data/trained
python -m training.train --data data/selfplay --evaluate weights
```

Outside a checkout, the wheel provides these modules under `catanbot`. Use `python -m catanbot.training.audit`, `python -m catanbot.training.selfplay` and `python -m catanbot.training.train`. Run `python -m catanbot.some_benchmarks.replay` to verify the archived games.

The first command checks the five shipped weights and the recorded board splits. The next two generate and check fresh data. Training writes three player-ready weight files, per-epoch metrics and split counts to a new directory. The last command scores the shipped models on the generated test sets. To score a new run, pass `--evaluate data/trained`. To play with it, use `ImmunityPlayer(weights_dir="data/trained")`.

For a small CPU check, use separate output directories.

```sh
python -m training.selfplay --device cpu --batch 3 --steps 384 --threads 1 --out data/small
python -m training.train --device cpu --epochs 1 --data data/small --out data/small-models
```

The original run used PyTorch 2.4.1, an RTX 3090, BF16 policy inference and 10 simulator threads. CPU inference uses FP32. The C++ shuffle implementation and small numerical differences can change actions, game lengths and learned weights. The repository includes the generator and [run record](record.json). It omits the large arrays of training positions.

## Targets and selection

[Self-play](selfplay.py) uses Clairo on both sides. The opening policy chooses placements. The main policy scores every position. The generator keeps every third decision from games with a winner and omits setup for Forecast. Future observations and hidden cards supply labels. Race and Forecast only see the mover's observation and Clairo's value estimate.

| Model | Training signal | Epoch selected |
| --- | --- | ---: |
| Race | Predict the winner, the opponent's hidden victory point count and who holds each award about 10 turns later. | 10 of 10 |
| Hand | Adjust Race's win estimate given the opponent's recorded victory point count. Fit only positions where the opponent holds cards. During play this count comes from a simulated hand. | 12 of 18 |
| Forecast | Predict the winner, both players' permanent point gains over 12 turns and whether either side wins sooner. Gains of four or more share one class. | 5 of 14 |

The final observation before the winning action supplies short-game point and award targets. [The loss functions](objectives.py) include the exact coefficients and validation criteria. [Training](train.py) reloads the best validation checkpoint before scoring the test set. Hand uses the selected Race model. Forecast reuses its fixed economy calculations.

## Which boards were used?

| Self-play data | Training boards | Validation boards | Test boards |
| --- | ---: | ---: | ---: |
| Race and Hand, shared | 10,452 | 1,318 | 1,316 |
| Forecast | 10,565 | 1,329 | 1,297 |

Each dataset has ten files. Files 001–008 train the models, 009 selects the checkpoint and 000 measures it. The [audit](audit.py) checks the board seeds and layouts across those files and all 224 scheduled head-to-head boards, including games outside the [85 archived replays](../some_benchmarks/). With `--data`, it also compares SHA-256 hashes of every generated board ID, feature and label in row order. Different data can still pass the board separation check.

The original splits had no shared boards. Different boards can yield identical features before a settlement is placed. In the Race test set, 136 of 100,797 rows matched training inputs during setup. An earlier pilot also examined that test set. The audit cannot check Clairo's original pretraining data.
