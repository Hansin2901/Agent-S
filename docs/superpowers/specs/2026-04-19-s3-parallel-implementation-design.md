# S3 Parallel Implementation Design

**Date:** 2026-04-19
**Canonical spec:** `gui_agents/s3_parallel/parallel_design.md`
**Status:** Approved — ready for implementation planning

---

## 1. Scope

Implement the `gui_agents/s3_parallel/` package as defined in `parallel_design.md`. This is a Tree-of-Thoughts orchestration layer over `AgentS3`. No changes to anything inside `gui_agents/s3/`.

---

## 2. File Layout

```
gui_agents/s3_parallel/
  __init__.py
  core/
    __init__.py
    trajectory.py
  memory/
    __init__.py
    tot_prompts.py
  agents/
    __init__.py
    branch_agent.py
    vm_interface.py
    tot_agent.py
    parallel_orchestrator.py
```

---

## 3. Reuse vs. New Code

### Reused directly (import, do not rewrite)

| Symbol | Source |
|--------|--------|
| `AgentS3` | `gui_agents.s3.agents.agent_s` |
| `Worker.generate_next_action` | inherited via `predict()` |
| `PROCEDURAL_MEMORY.VLM_EVALUATOR_PROMPT_COMPARATIVE_BASELINE` | `gui_agents.s3.memory.procedural_memory` |
| `THOUGHTS_ANSWER_TAG_FORMATTER`, `INTEGER_ANSWER_FORMATTER` | `gui_agents.s3.utils.formatters` |
| `call_llm_formatted` | `gui_agents.s3.utils.common_utils` |
| `split_thinking_response` | `gui_agents.s3.utils.common_utils` |
| `LMMAgent` | `gui_agents.s3.core.mllm` |

### New code (thin wiring layer only)

| File | What's new |
|------|-----------|
| `trajectory.py` | `TrajectoryStep`, `Trajectory` dataclasses (~15 lines) |
| `branch_agent.py` | `BranchAgent.__init__` + `clone()` (~60 lines) |
| `vm_interface.py` | `VMHandle` dataclass + `VMInterface` abstract stub (~30 lines) |
| `tot_agent.py` | `ToTAgent.select_trajectory()` in-memory judge (~50 lines) |
| `parallel_orchestrator.py` | `ParallelOrchestrator` round loop (~100 lines) |

---

## 4. Component Specifications

### 4.1 `trajectory.py`

Two plain dataclasses, no methods. Must be mutable — the orchestrator appends steps and sets `is_done`, `is_failed`, and `final_screenshot` during rollout:

```python
@dataclass
class TrajectoryStep:
    turn_count: int
    screenshot: bytes        # captured before action
    action_code: str
    plan: str
    reflection: Optional[str]

@dataclass
class Trajectory:
    branch_id: int
    initial_screenshot: Optional[bytes]
    steps: List[TrajectoryStep]
    final_screenshot: Optional[bytes]
    is_done: bool
    is_failed: bool
```

### 4.2 `tot_prompts.py`

Re-exports `PROCEDURAL_MEMORY.VLM_EVALUATOR_PROMPT_COMPARATIVE_BASELINE` so the parallel layer does not reach into `s3/memory` at call time.

```python
from gui_agents.s3.memory.procedural_memory import PROCEDURAL_MEMORY
TOT_SELECTOR_SYSTEM_PROMPT = PROCEDURAL_MEMORY.VLM_EVALUATOR_PROMPT_COMPARATIVE_BASELINE
```

### 4.3 `vm_interface.py`

`VMHandle` is a plain dataclass. `VMInterface` is an `abc.ABC` with 6 stub methods all raising `NotImplementedError`. No logic — pure contract.

```python
@dataclass
class VMHandle:
    vm_id: str

class VMInterface(abc.ABC):
    def spawn_vms(self, n: int) -> List[VMHandle]: ...
    def clone_vm(self, handle: VMHandle, n: int) -> List[VMHandle]: ...
    def make_branch_env(self, handle: VMHandle): ...
    def get_observation(self, handle: VMHandle) -> Dict: ...
    def step(self, handle: VMHandle, action_code: str) -> Tuple[Dict, float, bool, Dict]: ...
    def shutdown_vms(self, handles: List[VMHandle]) -> None: ...
```

`clone_vm(handle, 0)` must return `[]`. Source handle remains valid after cloning.

### 4.4 `branch_agent.py`

`BranchAgent` subclasses `AgentS3`. Adds two things only:

**`__init__`** — calls `grounding_agent_factory(**grounding_agent_factory_kwargs)` to build a fresh grounding agent (with `env=None`), then calls `super().__init__()`. Stores `_clone_init` dict containing factory ref + deepcopied kwargs.

**`clone()`** — constructs fresh shell via `BranchAgent(**deepcopy(self._clone_init))`, then transplants all state fields from spec section 6.1.2 (13 executor fields + 2 grounding agent fields):
- `executor.generator_agent.messages` (deepcopy)
- `executor.generator_agent.system_prompt` (deepcopy)
- `executor.reflection_agent.messages` (deepcopy)
- `executor.reflection_agent.system_prompt` (deepcopy)
- `executor.turn_count`
- `executor.worker_history` (deepcopy)
- `executor.reflections` (deepcopy)
- `executor.screenshot_inputs` (deepcopy)
- `executor.cost_this_turn`
- `executor.max_trajectory_length`
- `executor.enable_reflection`
- `executor.temperature`
- `executor.use_thinking`
- `grounding_agent.notes` (deepcopy)
- `grounding_agent.current_task_instruction` (deepcopy)

Then resets runtime bindings:
- `grounding_agent.env = None`
- `grounding_agent.obs = None`
- `grounding_agent.last_code_agent_result = None`

Ends with the 4 identity asserts from spec section 6.1.3.

**Why `reset()` during construction is safe:** `Worker.reset()` builds a system prompt with `call_code_agent` skipped (since `env=None`), but `clone()` immediately overwrites both `generator_agent.messages` and `generator_agent.system_prompt` with the source's correct versions. No regression.

**`grounding_agent_factory` pattern:** For OSWorld integration, factory is `OSWorldACI` with `env=None` in kwargs. `bind_vm_to_agent` sets the real env post-clone.

### 4.5 `tot_agent.py`

`ToTAgent` owns one `LMMAgent` instance (separate engine params from worker).

`select_trajectory(instruction, trajectories) -> int` builds messages entirely in memory:
1. System prompt: `TOT_SELECTOR_SYSTEM_PROMPT` with `<TASK_DESCRIPTION_INPUT>` and `<NUMBER OF TRAJECTORIES>` substituted.
2. Per-branch user messages: base64-encoded `initial_screenshot` bytes, base64-encoded `final_screenshot` bytes, and a text summary of steps (action_code + plan per step).
3. Calls `call_llm_formatted` with `[THOUGHTS_ANSWER_TAG_FORMATTER, INTEGER_ANSWER_FORMATTER]`.
4. Parses answer via `split_thinking_response`, returns `int(answer)` (1-based from the prompt).

Returns a 1-based integer. The caller (`ParallelOrchestrator._normalize_selector_output`) converts to 0-based.

### 4.6 `parallel_orchestrator.py`

`ParallelOrchestrator` owns master agent evolution and VM lifecycle. Constructor signature matches spec section 6.4 exactly.

Contains helpers from spec section 3:
- `_extract_single_action(actions)` — guards `[exec_code]` return shape
- `_parse_terminal_action(action_code)` — exact normalized match for `DONE`/`FAIL`
- `_normalize_selector_output(candidate, n_branches)` — 0-based and 1-based acceptance
- `_select_winner_with_retry(instruction, trajectories, max_retries=2)` — retry loop with random fallback
- `_run_branch_terminal_aware(branch, handle, instruction, branch_id, round_depth)` — per-branch step loop; terminal branches get noop placeholder steps, no model/VM calls
- `bind_vm_to_agent(vm_interface, branch, handle, branch_id)` — module-level helper that sets `env`, `obs`, resets `last_code_agent_result`, sets `branch_id`

`run(instruction)` follows the round lifecycle from spec section 3 verbatim:
- Ceil-based `max_rounds` computation
- Fan-out: reuse winner as branch 0, clone N-1 agents + N-1 VMs
- `ThreadPoolExecutor(max_workers=n_branches)` for concurrent branch execution
- Barrier before selection — all futures must complete before `_select_winner_with_retry`
- Exception-safe VM cleanup: loser VMs always shut down in `finally`; winner VM shut down in outer `finally`
- Episode exits when selected trajectory is done/failed or `max_steps` exhausted

---

## 5. Concurrency and Safety Invariants

- One `BranchAgent` + one `VMHandle` per thread; no shared mutable state between branches.
- `trajectories[i]` corresponds to `branch_id=i` — deterministic, not completion-order.
- Branch exceptions are isolated: produce a failed `Trajectory`, other branches continue, selection still runs.
- `VMInterface` methods must be safe for concurrent calls across **different** handles (no contract on same-handle concurrency).
- Terminal status is action-driven (`DONE`/`FAIL`). `env_done` from `vm_interface.step()` is telemetry only.

---

## 6. Key Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| ToT selector backend | In-memory judge (Option B) | No disk I/O; reuses same prompt/parser stack without duplicating ComparativeJudge file-path logic |
| VMInterface | Abstract stub only | No concrete backend specified; keeps orchestrator testable independently |
| `grounding_agent` construction during clone | `env=None` via factory | OSWorldACI accepts env=None; Worker.reset() handles it; clone() overwrites system prompt anyway |
| `s3/` changes | None | Hard scope boundary per parallel_design.md section 8 |
