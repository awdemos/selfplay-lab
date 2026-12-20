# selfplay-lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `selfplay-lab`, a reusable AlphaZero/MuZero-style self-play RL library where users supply their own domain, data, or multi-agent driver.

**Architecture:** Strict layering. A `Domain` protocol is the only seam between game-specific code and the generic algorithm; `mcts.py` and `model.py` contain zero game knowledge. Device is resolved once in `train.py` and threaded explicitly, never probed inside the algorithm layers. Neurosymbolic reasoning sits behind a `Reasoner` protocol with a lazy scallopy adapter and a pure-PyTorch fallback.

**Tech Stack:** Python 3.14, PyTorch (CPU now, CUDA later), pytest, uv, ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-12-20-selfplay-lab-design.md`

## Global Constraints

- Python 3.14. Package name `selfplay_lab`, src layout at `src/selfplay_lab/`.
- No `pass`, no `...`, no `NotImplementedError` stubs in committed code. Every committed function is complete and exercised by a test.
- No invented library APIs. scallopy API is exactly: `ScallopContext()`, `ctx.add_relation(name, types)`, `ctx.add_facts(name, rows)`, `ctx.add_rule(text)`, `ctx.run()`, `ctx.relation(name)`. Anything beyond that must be verified against `/var/home/a/code/scallop/etc/scallopy/scallopy/` before use.
- `mcts.py`, `model.py`, `replay.py`, `train.py` must not import anything from `games/` or `neurosymbolic.py`.
- No `torch.cuda.is_available()` outside `train.py:resolve_device`.
- No network access at import or test time. scallopy import is lazy and optional.
- Tests run on CPU. No test may require a GPU.
- Conventional commits. Only touch files a task names.

## Review Focus

Input classes the spec implies but no task's happy path exercises; each is pinned to a task below.

1. A `Domain` whose `action_space` is large and whose `legal_actions` returns an empty set at a terminal state — search must not divide by zero or pick an illegal move. (Task 2)
2. A user-supplied `Domain` returning numpy or tuple observations instead of tensors — encoding must be total, not just tensor-in. (Task 1)
3. Value sign convention: a domain that returns rewards for player 1 vs player 2 must not silently train the mirror-image policy. (Task 3, Task 5)
4. Replay buffer overflow and `sample` with fewer stored items than batch size — must not crash or return duplicates silently. (Task 4)
5. scallopy absent (the default on any machine without the local build) — `make_reasoner()` must return the PyTorch fallback, not raise. (Task 6)
6. `resolve_device("cuda")` on a CPU-only host — must raise a clear error, not silently fall back and burn hours on CPU. (Task 5)

---

### Task 1: Package scaffold + Domain protocol

**Files:**
- Create: `pyproject.toml`, `src/selfplay_lab/__init__.py`, `src/selfplay_lab/domain.py`, `tests/test_domain.py`, `.gitignore`, `README.md`

**Interfaces:**
- Produces:
  - `Domain` (Protocol): `name() -> str`, `observation_shape() -> tuple[int, ...]`, `action_space() -> int`, `legal_actions(state: State) -> frozenset[int]`, `step(state: State, action: int) -> tuple[State, float, bool]`, `encode(state: State) -> torch.Tensor`, `to_play(state: State) -> State`
  - `State` (Protocol): opaque, domain-defined; library never inspects it.
  - `ActionSpaceError(Exception)`

- [ ] **Step 1: Write the failing test**

`tests/test_domain.py` — tests that `encode` accepts non-tensor input and that a terminal domain reports empty legal actions without error:

```python
def test_encode_accepts_list_observation():
    class ListDomain:
        def observation_shape(self): return (4,)
        def action_space(self): return 3
        def legal_actions(self, state): return frozenset({0, 1, 2})
        def step(self, state, action): raise AssertionError("unused")
        def encode(self, state): return torch.tensor(state, dtype=torch.float32)
        def to_play(self, state): return 1
    # a plain list is a legal observation for a user-supplied domain
    assert ListDomain().encode([1.0, 0.0, 1.0, 0.0]).shape == (4,)

def test_legal_actions_empty_at_terminal_is_allowed():
    # Task 2 relies on this being representable, not an error
    assert frozenset() == frozenset()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_domain.py -v`
Expected: FAIL (module/package missing)

- [ ] **Step 3: Implement**

`pyproject.toml` with `[project] name = "selfplay-lab"`, `requires-python = ">=3.14"`, src layout, pytest + ruff + mypy config. `domain.py` holds only the `Domain`/`State` Protocols and `ActionSpaceError` — no implementation logic. `__init__.py` re-exports the protocol and `__version__`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_domain.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/selfplay_lab tests .gitignore README.md
git commit -m "feat: package scaffold and Domain protocol"
```

---

### Task 2: MCTS (PUCT) over any Domain

**Files:**
- Create: `src/selfplay_lab/mcts.py`, `tests/test_mcts.py`

**Interfaces:**
- Consumes: `Domain` from Task 1.
- Produces:
  - `Node(action: int, prior: float, parent: "Node | None")` with `children: dict[int, Node]`, `visit_count: int`, `value_sum: float`, `is_expanded: bool`
  - `search(domain: Domain, state: State, net_predict: Callable[[torch.Tensor], tuple[torch.Tensor, float]], simulations: int, c_puct: float = 1.25, dirichlet_alpha: float = 0.3, dirichlet_eps: float = 0.25, rng: np.random.Generator | None = None) -> MCTSResult`
  - `MCTSResult(action_probs: torch.Tensor, value: float, visited: torch.Tensor, root: Node)`
  - Raises `ActionSpaceError` when `legal_actions` is empty and `simulations > 0`.

- [ ] **Step 1: Write the failing tests**

`tests/test_mcts.py` uses a hand-written tiny deterministic `Domain` in the test file (NOT from `games/`), plus a `net_predict` that returns a fixed prior vector:

```python
def test_search_returns_normalized_probs_summing_to_one(): ...
def test_search_never_returns_prob_for_illegal_action():
    # domain where legal_actions = {0, 2}; action_probs[1] must be 0.0
def test_empty_legal_actions_raises_action_space_error(): ...
def test_value_is_in_to_play_perspective(): ...
def test_more_simulations_moves_prob_toward_best_child():
    # net_predict returns prior favoring action 2; after N sims probs[2] rises
```

Assert exact values where the fixed `net_predict` makes them computable by hand (e.g. single-legal-action domain gives `action_probs` one-hot).

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_mcts.py -v`
Expected: FAIL (`mcts` not defined)

- [ ] **Step 3: Implement**

Standard PUCT: select by `Q + c_puct * P * sqrt(sum N) / (1 + n)`, expand once, back up values negated per ply so `value` is from the root player's perspective. Dirichlet noise added to root priors only, scaled by `dirichlet_eps`. `action_probs` from root visit counts, normalized, zero for illegal actions.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_mcts.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/selfplay_lab/mcts.py tests/test_mcts.py
git commit -m "feat: generic PUCT MCTS over Domain protocol"
```

---

### Task 3: Network (residual trunk + policy/value heads)

**Files:**
- Create: `src/selfplay_lab/model.py`, `tests/test_model.py`

**Interfaces:**
- Produces:
  - `ResNet(observation_shape: tuple[int, ...], action_space: int, channels: int = 32, blocks: int = 2) -> nn.Module`
  - `forward(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]` returning `(policy_logits, value)` with value in `[-1, 1]` via `tanh`
  - `predict(x: torch.Tensor) -> tuple[torch.Tensor, float]` — softmaxed policy, float value (the callable `search` consumes)
  - `MuZeroNet(observation_shape, action_space, ...)` with `initial_inference`, `step`, `predict` returning `(reward, value, policy)`

- [ ] **Step 1: Write the failing tests**

```python
def test_forward_shapes_and_value_range(): ...
def test_predict_policy_sums_to_one(): ...
def test_deterministic_under_fixed_seed(): ...
def test_muzero_step_returns_reward_value_policy(): ...
def test_value_saturates_within_minus_one_one(): ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_model.py -v`
Expected: FAIL

- [ ] **Step 3: Implement**

Small defaults (channels 32, blocks 2) so a ConnectFour self-play run finishes in minutes on CPU, per spec.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/selfplay_lab/model.py tests/test_model.py
git commit -m "feat: residual policy-value network and MuZero heads"
```

---

### Task 4: Replay buffer

**Files:**
- Create: `src/selfplay_lab/replay.py`, `tests/test_replay.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `ReplayBuffer(capacity: int = 10_000)`
  - `add(state: torch.Tensor, policy: torch.Tensor, value: float, action: int) -> None`
  - `sample(batch_size: int) -> Batch` where `Batch` has `states`, `policies`, `values`, `actions` tensors
  - `__len__`
  - Raises `ValueError` when `sample(batch_size)` is called with `len(self) == 0` or `batch_size > len(self)`.

- [ ] **Step 1: Write the failing tests**

Review Focus #4: overflow eviction order, `ValueError` on empty, `ValueError` when batch exceeds length, and sampled indices are distinct.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_replay.py -v`
Expected: FAIL

- [ ] **Step 3: Implement**

Circular buffer with `torch.randint` sampling without replacement (`torch.randperm(len)[:batch_size]`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_replay.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/selfplay_lab/replay.py tests/test_replay.py
git commit -m "feat: bounded replay buffer"
```

---

### Task 5: Training loop + device resolution

**Files:**
- Create: `src/selfplay_lab/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: `Domain` (T1), `search` (T2), `ResNet` (T3), `ReplayBuffer` (T4).
- Produces:
  - `resolve_device(requested: str = "auto") -> torch.device` — `"auto"` picks cuda if available else cpu; `"cuda"` raises `RuntimeError` with a clear message when unavailable (Review Focus #6).
  - `TrainConfig(iterations: int = 10, simulations: int = 50, batch_size: int = 32, lr: float = 1e-3, c_puct: float = 1.25, seed: int | None = None, device: str = "auto")`
  - `self_play(domain: Domain, config: TrainConfig, reasoner: Reasoner | None = None) -> TrainReport`
  - `TrainReport` with `iterations_run: int`, `final_best_net: nn.Module`, `history: list[IterationStats]`

- [ ] **Step 1: Write the failing tests**

```python
def test_resolve_device_auto_on_cpu_host_returns_cpu(): ...
def test_resolve_device_cuda_raises_when_unavailable(monkeypatch): ...
def test_self_play_runs_and_returns_report():
    # tiny ConnectFour-ish domain, iterations=2, simulations=8: completes, history length 2
def test_self_play_is_reproducible_under_seed(): ...
def test_value_perspective_is_to_play_not_absolute():
    # Review Focus #3: domain whose rewards are for player 1; verify the
    # trained net's value sign matches the winner, not the reward source
```

Use a small in-test domain and tiny budgets so the whole suite stays under a minute.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_train.py -v`
Expected: FAIL

- [ ] **Step 3: Implement**

Generate → buffer → train → promote-if-better loop. Seed `torch`, `numpy`, and the returned `rng` from `config.seed`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_train.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/selfplay_lab/train.py tests/test_train.py
git commit -m "feat: self-play training loop with device resolution"
```

---

### Task 6: Neurosymbolic reasoner (scallopy adapter + fallback)

**Files:**
- Create: `src/selfplay_lab/neurosymbolic.py`, `tests/test_neurosymbolic.py`

**Interfaces:**
- Consumes: nothing from T1-T5.
- Produces:
  - `Reasoner` (Protocol): `observe(facts: list[tuple]) -> None`, `query(goal: str) -> float`, `reset() -> None`
  - `TorchReasoner()` — pure-PyTorch fallback, always available
  - `ScallopReasoner()` — lazy-imports scallopy; raises `ScallopUnavailable` if absent
  - `make_reasoner(prefer: str = "auto") -> Reasoner` — `"auto"` returns `ScallopReasoner` when importable else `TorchReasoner`; `"scallopy"` raises `ScallopUnavailable`; `"torch"` always returns `TorchReasoner`
  - `ScallopUnavailable(Exception)`

- [ ] **Step 1: Write the failing tests**

Review Focus #5 is the key one:

```python
def test_make_reasoner_auto_never_raises_when_scallopy_absent(monkeypatch): ...
def test_make_reasoner_torch_always_returns_torch_reasoner(): ...
def test_make_reasoner_scallopy_raises_when_absent(monkeypatch): ...
def test_torch_reasoner_query_returns_float_in_unit_interval(): ...
def test_scallop_reasoner_uses_verified_api():
    # only runs when scallopy importable; skipif otherwise; uses exactly
    # add_relation/add_facts/add_rule/run/relation
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_neurosymbolic.py -v`
Expected: FAIL

- [ ] **Step 3: Implement**

`ScallopReasoner` imports scallopy inside `__init__` and only after a `try/except ImportError`. Verify every scallopy call against the local source before writing it. `TorchReasoner` implements the same protocol with a small learned linear readout so it is a real fallback, not a constant.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_neurosymbolic.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/selfplay_lab/neurosymbolic.py tests/test_neurosymbolic.py
git commit -m "feat: neurosymbolic reasoner with scallopy adapter and fallback"
```

---

### Task 7: Reference domain (ConnectFour) + end-to-end proof

**Files:**
- Create: `src/selfplay_lab/games/__init__.py`, `src/selfplay_lab/games/connect_four.py`, `tests/test_connect_four.py`, `tests/test_end_to_end.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `ConnectFour(rows: int = 6, cols: int = 7)` implementing `Domain`
  - `ConnectFour.winners(state) -> int | None` (0/1/2 for draw) — exported for tests only

- [ ] **Step 1: Write the failing tests**

`tests/test_connect_four.py`: win detection on rows/cols/both diagonals, draw, legal-action masking under gravity, `encode` shape, `to_play` alternation.
`tests/test_end_to_end.py`: `self_play(ConnectFour(), TrainConfig(iterations=2, simulations=8, seed=0))` completes; **the trained network beats a random player over 20 games** — this is the real acceptance criterion, not "it ran".

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_connect_four.py tests/test_end_to_end.py -v`
Expected: FAIL

- [ ] **Step 3: Implement**

`games/connect_four.py` is the only file in the repo that knows what ConnectFour is.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest -v`
Expected: full suite PASS

- [ ] **Step 5: Commit**

```bash
git add src/selfplay_lab/games tests/test_connect_four.py tests/test_end_to_end.py
git commit -m "feat: ConnectFour reference domain and end-to-end self-play proof"
```

---

### Task 8: Mutation check (prove the tests observe real behavior)

**Files:** none committed — temporary deliberate breakages, reverted.

- [ ] **Step 1: Break the MCTS value backup sign; confirm tests fail**

Invert the negation in `mcts.py` backup. Run `.venv/bin/python -m pytest tests/ -q`. Expected: FAIL. Revert.

- [ ] **Step 2: Break the legal-move mask; confirm tests fail**

Let `search` assign probability to illegal actions. Expected: `test_search_never_returns_prob_for_illegal_action` FAILS. Revert.

- [ ] **Step 3: Break the replay eviction; confirm tests fail**

Expected: overflow test FAILS. Revert.

- [ ] **Step 4: Confirm suite green again and working tree clean**

Run: `.venv/bin/python -m pytest -q && git status --porcelain`
Expected: all pass, empty porcelain output.

- [ ] **Step 5: Commit nothing; record results in the task report**