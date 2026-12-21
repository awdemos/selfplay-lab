# selfplay-lab

A general-purpose AlphaZero/MuZero-style self-play engine for Python and PyTorch.
It is not a game library and not a collection of demos: it is the learning
machine itself, and the game is whatever you hand it.

Implement one protocol, the `Domain`, and the engine will teach itself to play
your zero-sum problem: search, network, replay, and the training loop contain no
game knowledge. Point it at Connect Four to watch it work, then point it at
inventory rebalancing, scheduling, resource allocation, or your own
multi-agent system. If your problem has a state, legal moves, and a winner,
this engine applies.

![self-play demo: an untrained net wanders, a trained net sharpens, and search finds a forced win](docs/demo.gif)

*Real engine output, captured from a live self-play run: untrained weights
first, then 25 self-play iterations later. Left: the board. Right: the
search's own visit counts and policy per column. Every number in the video
comes from this repository's code, not a mock.*

## Why this exists

Most "AlphaZero implementations" are tied to one game. This one is the
opposite shape: a stable core with a single seam.

- **Generic search.** PUCT MCTS over any `Domain`: action space, legal moves,
  encoding, and step are all you provide.
- **Self-play training.** The engine generates its own data by playing itself,
  so there is no dataset to collect and no labels to buy.
- **Neurosymbolic reasoning chains, built in.** A `Reasoner` sits beside the
  network and inside the search: every expanded node feeds its position to
  the reasoner as ground facts, and each candidate action's prior is biased
  by the reasoner's `query` score before the tree commits a single visit.
  Rules, invariants, and derived facts can therefore steer which moves the
  search even considers, structure that sampling alone can never discover.
  It uses [scallopy](https://github.com/scallopy/scallopy) (differentiable
  logic) when present and a learned PyTorch readout when not, behind one
  protocol. A neutral reasoner (score 0.5) is a provable no-op, so wiring one
  in never distorts search by accident.
- **Yours end to end.** No CLI, no bundled game, no telemetry. A library with
  a small surface: `Domain`, `search`, `ResNet`, `MuZeroNet`, `ReplayBuffer`,
  `Reasoner`, `self_play`.

## Sixty seconds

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

`step` returns the reward **for the player who just moved**; the search
negates per ply, so you never think about perspective again downstream.

## What it is good for

- **Zero-sum games and puzzles** where you want a strong player without
  hand-engineered evaluation: Connect Four (included, small enough to verify
  optimality), tic-tac-toe variants, any two-player perfect-information game
  you can encode.
- **Combinatorial optimization recast as a game**: allocation, scheduling,
  routing, budget splits. One side proposes, the other constrains; the value
  head learns what good looks like for your objective.
- **Adversarial testing and red-teaming**: self-play against your own
  defenses, or a generated opponent for a system you are hardening.
- **Multi-agent dynamics**: the loop is symmetric in the players, so you can
  drive it from your own MAS instead of a fixed rule set.
- **Neurosymbolic research**: the `Reasoner` seam is a place to test how
  symbolic structure changes what search finds, with the neural side held
  fixed.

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

`TrainConfig(device=...)` takes `"auto"`, `"cpu"`, or `"cuda"`. `"auto"` uses
CUDA when available. `"cuda"` on a CPU-only host raises instead of silently
degrading, so a training run never quietly spends hours on the wrong device.

## Neurosymbolic reasoning

`make_reasoner("auto")` uses scallopy when it is importable and falls back to a
pure-PyTorch reasoner when it is not. scallopy is optional and imported lazily;
nothing here requires it.

Point it at a build with either the `scallopy_path=` argument or the
`SELFPLAY_SCALLOPY_PATH` environment variable:

```bash
SELFPLAY_SCALLOPY_PATH=/path/to/scallop-build .venv/bin/python -m pytest -q
```

Without it the two scallopy adapter tests skip and the fallback path is what runs.

## Tests

```
.venv/bin/python -m pytest -q            # CPU/GPU agnostic, no network
.venv/bin/python -m pytest -q -m "not slow"   # skip the training run
```

## License

MIT + NO CLAUDE + NO OPENAI License (MITNCOAI-1.0). See [LICENSE](LICENSE).