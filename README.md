# selfplay-lab

Reusable AlphaZero/MuZero-style self-play reinforcement learning in Python and
PyTorch. The domain is always yours: implement the `Domain` protocol and hand it
to the training loop. Search, network, replay, and training contain no game
knowledge.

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