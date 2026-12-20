# selfplay-lab Design

**Date:** 2026-12-20
**Status:** Approved by Andrew (approach 3, CPU-first / device-gated)

## Intent and why

A reusable AlphaZero/MuZero-style self-play RL library in Python/PyTorch. Users
are expected to either train it toward their own goal, feed it their own data, or
have their own multi-agent system drive it. That makes this a **library with a
stable public surface**, not a CLI demo: the game/domain is always someone else's.

The original brief (Dec 19 session) fixed the constraints: complete runnable
typed Python, no `pass`/`...` stubs, no invented library APIs, game-specific code
strictly separated from the generic algorithm, and scallopy isolated behind an
adapter with a pure-PyTorch fallback.

## Goals

- Generic self-play loop (AlphaZero-style MCTS + value/policy network) that works
  against any domain implementing a small `Domain` protocol.
- A `Domain` protocol so users plug in their own game, data, or MAS.
- MuZero-shaped latent rollout option behind the same interface (shared
  representation/prediction heads, pluggable dynamics).
- Neurosymbolic reasoning available through an adapter over the local scallopy
  build, with a pure-PyTorch fallback when scallopy is absent.
- Device-agnostic: develop and test on CPU, train on CUDA when there is disk
  headroom. No device choice leaks into the algorithm.
- Full test suite green on CPU, no GPU required to run tests.

## Non-goals

- Not a distributed/multi-node training system. One process, one environment.
- Not a hyperparameter-search or benchmark-suite framework.
- No bundled pretrained weights or checkpoints.
- No GUI.

## Anti-goals (failure even if it technically works)

- A design where adding a new domain requires editing the algorithm. That is the
  single thing the brief forbids and the thing that would make the library useless.
- Stub functions that pass CI but do nothing.
- Tests that mock the algorithm instead of exercising it.

## Constraints

- Python 3.14, PyTorch, pytest. `uv` for env management.
- **Device:** torch is installed for whichever accelerator the host actually has.
  An early size estimate wrongly ruled out the GPU path; measuring the real wheels
  showed the CUDA build is modest, so it is installed and `device="auto"` prefers
  it. See the Environment section of AGENTS.md.
- scallopy is an optional local PyO3 build, located via `SELFPLAY_SCALLOPY_PATH`
  or an explicit argument rather than a baked-in path. API: `ScallopContext`,
  `add_relation`, `add_facts`, `add_rule`, `run`, `relation`. Imported lazily.
- No third-party CDNs; no network calls at import or test time.

## Approaches

1. **CUDA torch now.** Real GPU self-play immediately. Initially set aside on an
   over-estimated size; the measured cost is modest and it is installed now.
2. **CPU-only torch 2.6 on Python 3.12.** Small install. Rejected: no cp314 CPU
   wheels exist, so it forces a Python downgrade and a scallopy `.so` rebuild,
   losing the working binding for a version pin with no upside.
3. **CPU-first, device-gated (chosen).** Same code either way; device is a run-time
   flag (`cpu`/`cuda`/`auto`). Develops and tests today on CPU; the CUDA training
   run is a later opt-in once disk is reclaimed. Costs one flag.

Chosen: 3. It keeps the deliverable testable on any host regardless of GPU, and
the Domain/algorithm split means the device never reaches the algorithm layer.

## The how (decided)

- Package `selfplay_lab`, src layout, `pyproject.toml`, ruff + mypy config.
- Layers, strictly separated:
  - `domain.py` — the `Domain` protocol users implement (observation encoding,
    action space, legal moves, step, terminal, reward).
  - `mcts.py` — generic PUCT search over any `Domain`. No game knowledge.
  - `model.py` — generic residual trunk + policy/value heads; MuZero-style
    representation/dynamics/prediction heads optional.
  - `replay.py` — bounded replay buffer, sample weighting.
  - `train.py` — self-play loop: generate, train, promote, repeat.
  - `neurosymbolic.py` — `Reasoner` protocol; `ScallopReasoner` (adapter, lazy
    import) and `TorchReasoner` (pure-PyTorch fallback); `make_reasoner()`.
  - `games/` — reference domains kept strictly out of the algorithm (ConnectFour
    is the test vehicle; it is small enough to prove optimality).
- Device is resolved once in `train.py` via a `resolve_device(str)` helper and
  threaded through as an explicit argument. Never `torch.cuda.is_available()`
  inside `mcts.py` or `model.py`.

## What's left to the builder

- Exact residual block width/depth defaults (small: this must train a ConnectFour
  on CPU in minutes, not hours).
- Exact PUCT constant defaults (`c_puct` 1.25, Dirichlet noise eps/alpha) —
  standard values unless tests show otherwise.
- Replay buffer capacity default.

## Verification bar

`pytest` green on CPU with no GPU. Plus a mutation check: deliberately breaking
the MCTS value backup or the legal-move mask must fail tests, proving the tests
observe real behavior rather than passing by construction.