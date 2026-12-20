# AGENTS.md — selfplay-lab operating notes

Machine-readable interface for coding agents working in this repo.

## What this is

A reusable AlphaZero/MuZero-style self-play RL library. The domain is always the
user's: they train it toward their own goal, feed their own data, or drive it from
their own multi-agent system. That makes this a library with a stable public
surface, not a CLI demo.

## Layout (layering is the whole design)

| Module | Responsibility | May import |
| --- | --- | --- |
| `domain.py` | `Domain` / `State` protocol. The only seam. | nothing |
| `mcts.py` | Generic PUCT search. | `domain` |
| `model.py` | Residual policy/value trunk + MuZero heads. | nothing |
| `replay.py` | Bounded replay buffer. | nothing |
| `neurosymbolic.py` | `Reasoner` protocol: scallopy adapter + fallback. | nothing |
| `train.py` | Self-play loop; the only place device is resolved. | all of the above |
| `games/` | Reference domains. The only files that know a game. | `domain` |

**Hard rules:**
- `mcts.py`, `model.py`, `replay.py`, `neurosymbolic.py` must never import from
  `games/`. If a test needs `games/` to exercise search, the layering is broken.
- `torch.cuda.is_available()` appears only in `train.py:resolve_device`. Never in
  the algorithm layers — a CPU test run and a GPU training run must execute the
  same code.
- No `pass`, `...`, or `NotImplementedError` stubs in committed code.

## Environment

- Python 3.14, venv at `.venv`, managed with `uv`.
- Install editable after pulling: `uv pip install --python .venv/bin/python -e . --no-deps`
- **CUDA torch is installed and preferred** (`2.14.1+cu126`, RTX 4060 Ti sm_89).
  `device="auto"` resolves CUDA -> MPS -> CPU and uses the GPU whenever torch can
  see one. An earlier note here claimed CUDA was unaffordable; that was wrong —
  it is ~2.1GB of downloads, not 15GB. `/var/home` sits at ~21-27G free, so
  watch it, but GPU training works today.
- To move to a CUDA build, uv treats `torch==2.16.0+cpu` as satisfying
  `torch==2.16.0` and no-ops; you need
  `uv pip install --reinstall --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu126`.
- Device tensors: domains build encodings on CPU. `_batch_predict` is the single
  place that crosses to the device and back, so a GPU run does not mix devices.
  Keep it that way; new device transfers outside that boundary reintroduce the
  bug this fixed.
- scallopy is optional. Local cp314 build at
  `/var/home/a/code/scallop/etc/scallopy`, imported lazily. Verified API surface
  is exactly: `ScallopContext()`, `add_relation`, `add_facts`, `add_rule`, `run`,
  `relation`. Verify against that tree before using anything else.
- Note: CUDA and CPU RNG streams differ, so the same seed gives different games
  per device. Acceptance thresholds are pinned against CPU runs.

## Verification

```bash
.venv/bin/python -m pytest -q            # 59 tests, ~20s, CPU only
.venv/bin/python -m pytest -q -m "not slow"   # skips the training run
.venv/bin/ruff check src tests
.venv/bin/mypy
```

All four must be clean before claiming done. `tests/test_end_to_end.py` is marked
`slow` and is the real acceptance criterion: a trained net must beat a random
player, not merely "run".

## Conventions

- Conventional commits.
- `State` stays opaque in `domain.py`; a domain module declares its own concrete
  state alias (see `ConnectFourState`) so mypy can see through it. Do not widen
  `State` to placate the type checker.
- Value convention: `Domain.step` returns the reward **for the player who just
  moved**. Search negates per ply; `train.py` flips the terminal reward so stored
  targets are the game-starter's perspective. Getting this backwards trains the
  mirror-image policy — `test_value_target_matches_winner_perspective` exists for
  that.

## Mutation checks that earned their place

Deliberately breaking these must fail the suite. If one passes, the test is
theater:

- value backup sign in `mcts.py::_backup` → caught
- replay eviction order in `replay.py::add` → caught
- terminal reward flip in `train.py::_generate` → caught
- expanding all actions instead of legal ones in `mcts.py::_expand` → caught

The last one was found by mutation testing, not review: the final `legal_mask`
multiply silently absorbed an illegal-expansion bug, so the probability mask
looked correct while the tree grew illegal children. The mask is defense in
depth; `_expand` is the actual guarantee. Test
`test_search_never_expands_illegal_children` pins it.

## Known host gotcha

Long test or build commands through the background terminal wrapper die with
`open terminal failed: not a terminal`. Detach with
`systemd-run --user --unit=<name> --collect ... /bin/sh -c '... > /tmp/x.log 2>&1'`
and read the log.