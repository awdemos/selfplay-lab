# selfplay-lab

<!-- product-intro-video -->
<a href="https://github.com/awdemos/selfplay-lab/releases/download/intro-video/awdemos-selfplay-lab-intro.mp4?v=3"><img src="https://github.com/awdemos/selfplay-lab/releases/download/intro-video/awdemos-selfplay-lab-preview.gif?v=3" alt="SelfPlay Lab intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/selfplay-lab/releases/download/intro-video/awdemos-selfplay-lab-intro.mp4?v=3">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/selfplay-lab/releases/download/intro-video/awdemos-selfplay-lab-poster.jpg?v=3">Poster image</a></p>
<!-- /product-intro-video -->


A Python and PyTorch library for AlphaZero/MuZero-style self-play training. You implement one protocol, the `Domain`, and the engine supplies the search, the policy/value network, the replay buffer, and the training loop. Current version is 0.1.0.

![self-play demo captured from a run of this repository](docs/demo.gif)

The image above is a capture of a self-play run in this repository: an untrained network on the left of each frame and a trained one on the right, with the search's visit counts and policy per column. A copy of the same capture is at `docs/demo.mp4`.

## What it does

The core contains no game knowledge. Everything domain specific arrives through the `Domain` protocol: action space, legal moves, state encoding, and the step function.

- **Generic search.** Monte Carlo Tree Search (MCTS) using the PUCT rule (predictor upper confidence trees for trees), which balances visiting well-rated moves against trying untried ones.
- **Self-play training.** The engine generates its own data by playing itself, so there is no dataset to collect and no labels to produce by hand.
- **Policy and value networks.** A residual trunk that predicts both the next move and who is likely to win from the position. `model.py` also carries MuZero-style heads (dynamics in the latent space rather than on the raw state).
- **Optional symbolic reasoner.** "Neurosymbolic" here means a symbolic reasoner working alongside the neural network. A `Reasoner` receives every expanded node as ground facts, and its `query` score biases the prior of each candidate action before the tree commits visits. A neutral reasoner returns a constant score, so it leaves the priors unchanged.
- **Small surface.** `Domain`, `search`, `ResNet`, `MuZeroNet`, `ReplayBuffer`, `Reasoner`, `self_play`. No CLI, no telemetry.

## Requirements and setup

Python 3.14 or newer. The runtime dependencies are `torch` and `numpy`; the development group adds `pytest`, `ruff`, and `mypy`.

```bash
python -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m pip install pytest ruff mypy
```

## Quickstart

```python
import torch
from selfplay_lab import train
from selfplay_lab.games import ConnectFour

report = train.self_play(
    ConnectFour(),
    train.TrainConfig(iterations=5, simulations=64, seed=0, device="cpu"),
)
policy, value = report.final_best_net.predict(torch.zeros(1, 2, 6, 7))
```

Bring your own domain by implementing the protocol:

```python
class MyDomain:
    def name(self) -> str: ...
    def observation_shape(self) -> tuple[int, ...]: ...
    def action_space(self) -> int: ...
    def initial_state(self): ...
    def legal_actions(self, state) -> frozenset[int]: ...
    def step(self, state, action): ...       # (next_state, reward_for_mover, terminal)
    def encode(self, state) -> torch.Tensor: ...
    def to_play(self, state) -> int: ...
```

`step` returns the reward for the player who just moved. The search negates it per ply, so you do not have to track perspective downstream.

## Example use cases

The requirement is a two-player zero-sum domain with a state, legal moves, an encoding, and a terminal reward. Two examples that fit:

- Two-player perfect-information games, such as the Connect Four reference domain in `src/selfplay_lab/games/connect_four.py`, which the tests use.
- Combinatorial problems recast as a game, where one side proposes and the other constrains, and the value head learns the objective.

## Layout

| Module | Responsibility |
| --- | --- |
| `domain.py` | The `Domain` / `State` protocol. The only seam. |
| `mcts.py` | Generic PUCT search. No domain knowledge. |
| `model.py` | Residual policy/value trunk, plus MuZero heads. |
| `replay.py` | Bounded replay buffer. |
| `train.py` | Self-play loop and `resolve_device`. |
| `neurosymbolic.py` | `Reasoner` protocol: scallopy adapter, PyTorch fallback. |
| `games/` | Reference domains. The only files that know what a game is. |

## Device

`TrainConfig(device=...)` takes `"auto"`, `"cpu"`, or `"cuda"`. `"auto"` uses CUDA when available. `"cuda"` on a CPU-only host raises instead of falling back, so a run does not quietly spend hours on the wrong device.

## Neurosymbolic reasoning

`make_reasoner("auto")` uses scallopy when it is importable and falls back to a pure-PyTorch reasoner when it is not. scallopy is an optional third-party dependency and is imported lazily; nothing else requires it.

Point it at a build with the `scallopy_path=` argument or the `SELFPLAY_SCALLOPY_PATH` environment variable. Both are optional:

```bash
SELFPLAY_SCALLOPY_PATH=/path/to/scallop-build .venv/bin/python -m pytest -q
```

Without it, the scallopy adapter tests skip and the fallback path is what runs.

## Tests and checks

```bash
.venv/bin/python -m pytest -q                  # CPU/GPU agnostic, no network
.venv/bin/python -m pytest -q -m "not slow"    # skip the longer training run
.venv/bin/python -m ruff check src tests       # lint, line length 100
.venv/bin/python -m mypy                       # type check src/selfplay_lab
```

The `slow` marker is defined in `pyproject.toml` for tests that take longer than a second.

## License

`LicenseRef-MITNCOAI-1.0`, as declared in `pyproject.toml`. See [LICENSE](LICENSE) for the terms.
