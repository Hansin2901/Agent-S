# S3 Parallel Design (Streamlined)

## 1) Purpose

S3 Parallel is a Tree-of-Thoughts orchestration layer over Agent-S3.

It executes `N` candidate branches for up to `D` steps per round, selects one winner trajectory, and carries only that winning `(agent, VM)` pair into the next round.

Scope boundaries:

- No code changes inside `gui_agents/s3/`.
- No VM provisioning internals in this layer.
- Per-round execution is concurrent across branches, with a barrier before selection.

## 2) Canonical Mental Model

There is exactly one master state at any time: winner agent `A` + winner VM handle.

At each round:

1. Reuse winner pair as branch 0.
2. Create `N-1` agent clones from the winner agent.
3. Create `N-1` VM clones from the winner VM snapshot lineage.
4. Bind branch `i` to VM handle `i` in order.
5. Run all branches concurrently for `round_depth` steps each (`round_depth <= D`).
6. Select one winner trajectory.
7. Keep only winner pair; shut down all loser VMs.

Important invariant: branching is snapshot cloning, not reset.

- `env.reset()` is not part of branch fan-out.
- `clone_vm(source, k)` must produce exact runtime copies of `source`.
- Winner VM persists between rounds and becomes the next cloning source.

## 3) Round Lifecycle

```python
from concurrent.futures import ThreadPoolExecutor, as_completed
import random


class ParallelOrchestrator:
    def _extract_single_action(self, actions):
        # AgentS3.predict currently returns [exec_code]. Guard this explicitly.
        if (
            isinstance(actions, (list, tuple))
            and len(actions) == 1
            and isinstance(actions[0], str)
        ):
            return actions[0]
        raise ValueError(f"Expected a single action string, got: {actions!r}")

    def _parse_terminal_action(self, action_code: str) -> str | None:
        normalized = action_code.strip().upper()
        if normalized == "DONE":
            return "done"
        if normalized == "FAIL":
            return "fail"
        return None

    def _normalize_selector_output(self, candidate, n_branches: int) -> int | None:
        # Canonical contract is 1-based trajectory numbering from ComparativeJudge.
        # Convert to the 0-based branch index used by Python lists.
        if not isinstance(candidate, int):
            return None
        if 1 <= candidate <= n_branches:
            return candidate - 1
        return None

    def _select_winner_with_retry(self, instruction, trajectories, max_retries=2):
        n = len(trajectories)
        valid_indices = list(range(n))
        for _ in range(max_retries + 1):
            try:
                candidate = self.tot_agent.select_trajectory(instruction, trajectories)
            except Exception:
                candidate = None
            normalized_idx = self._normalize_selector_output(candidate, n)
            if normalized_idx is not None:
                return normalized_idx
        return random.choice(valid_indices)

    def _run_branch_terminal_aware(
        self,
        branch,
        handle,
        instruction,
        branch_id,
        round_depth,
    ):
        current_obs = self.vm_interface.get_observation(handle)
        traj = Trajectory(
            branch_id=branch_id,
            initial_screenshot=current_obs["screenshot"],
            steps=[],
            final_screenshot=None,
            is_done=False,
            is_failed=False,
        )

        terminal = False
        for turn in range(round_depth):
            if terminal:
                # Fixed-length logging with no model or VM side effects.
                traj.steps.append(
                    TrajectoryStep(
                        turn_count=turn,
                        screenshot=current_obs["screenshot"],
                        action_code="# terminal_noop",
                        plan="branch already terminal",
                        reflection=None,
                    )
                )
                continue

            screenshot = current_obs["screenshot"]
            info, actions = branch.predict(instruction, current_obs)
            action_code = self._extract_single_action(actions)

            # DONE/FAIL are real actions and are executed once when emitted.
            # step() mirrors env.step(...) semantics used in osworld_setup/s3.
            current_obs, reward, env_done, env_info = self.vm_interface.step(
                handle, action_code
            )

            traj.steps.append(
                TrajectoryStep(
                    turn_count=turn,
                    screenshot=screenshot,
                    action_code=action_code,
                    plan=info.get("plan", ""),
                    reflection=info.get("reflection"),
                )
            )

            terminal_kind = self._parse_terminal_action(action_code)
            if terminal_kind == "done":
                traj.is_done = True
                terminal = True
            elif terminal_kind == "fail":
                traj.is_failed = True
                terminal = True

        traj.final_screenshot = current_obs["screenshot"]
        return traj

    def run(self, instruction):
        A = BranchAgent(...)
        winner_handle = self.vm_interface.spawn_vms(1)[0]

        assert self.n_branches >= 1
        assert self.depth >= 1
        assert self.max_steps >= 1

        max_rounds = (self.max_steps + self.depth - 1) // self.depth
        steps_used = 0
        selected_trajectory = None

        try:
            for _round in range(max_rounds):
                round_depth = min(self.depth, self.max_steps - steps_used)
                if round_depth <= 0:
                    break

                # Expand from winner
                if self.n_branches > 1:
                    new_handles = self.vm_interface.clone_vm(
                        winner_handle, self.n_branches - 1
                    )
                else:
                    new_handles = []

                all_handles = [winner_handle] + new_handles
                branches = [A] + [A.clone() for _ in range(self.n_branches - 1)]

                # Required rebind after clone
                for i in range(self.n_branches):
                    bind_vm_to_agent(
                        self.vm_interface,
                        branches[i],
                        all_handles[i],
                        branch_id=i,
                    )

                trajectories = [None] * self.n_branches
                winner_idx = None
                try:
                    with ThreadPoolExecutor(max_workers=self.n_branches) as pool:
                        future_to_idx = {
                            pool.submit(
                                self._run_branch_terminal_aware,
                                branches[i],
                                all_handles[i],
                                instruction,
                                i,
                                round_depth,
                            ): i
                            for i in range(self.n_branches)
                        }
                        for future in as_completed(future_to_idx):
                            i = future_to_idx[future]
                            try:
                                trajectories[i] = future.result()
                            except Exception as e:
                                trajectories[i] = Trajectory(
                                    branch_id=i,
                                    initial_screenshot=None,
                                    steps=[
                                        TrajectoryStep(
                                            turn_count=0,
                                            screenshot=b"",
                                            action_code=(
                                                f"# branch_exception: {type(e).__name__}"
                                            ),
                                            plan="branch worker raised",
                                            reflection=str(e),
                                        )
                                    ],
                                    final_screenshot=None,
                                    is_done=False,
                                    is_failed=True,
                                )

                    # Barrier reached: all branch trajectories are ready
                    winner_idx = self._select_winner_with_retry(instruction, trajectories)
                    A = branches[winner_idx]
                    winner_handle = all_handles[winner_idx]
                    selected_trajectory = trajectories[winner_idx]
                    steps_used += round_depth

                finally:
                    if winner_idx is None:
                        self.vm_interface.shutdown_vms(all_handles)
                        winner_handle = None
                    else:
                        loser_handles = [
                            h for i, h in enumerate(all_handles) if i != winner_idx
                        ]
                        self.vm_interface.shutdown_vms(loser_handles)

                if selected_trajectory.is_done or selected_trajectory.is_failed:
                    break
        finally:
            if winner_handle is not None:
                self.vm_interface.shutdown_vms([winner_handle])

        return selected_trajectory
```

VM count invariant:

- During a round: `N` VMs alive.
- Between rounds: `1` VM alive (the winner).

Concurrency invariant:

- Branch-to-VM binding is one-to-one for the entire round.
- Selection starts only after all branch futures complete.
- Trajectory ordering is by `branch_id` index, not completion order.

## 4) Budgeting and Parameters

- `n_branches` (default `3`): branches per round.
- `depth` (default `3`): max steps per branch in a full round.
- `max_steps` (default `15`): hard selected-trajectory budget in S3 terms.
- `max_rounds` (derived): `(max_steps + depth - 1) // depth`.
- `round_depth` (per-round): `min(depth, max_steps - steps_used)`.

Step-budget invariant:

- Selected trajectory steps are hard-capped by `max_steps`.
- If the selected branch never terminates early, it uses exactly `max_steps` steps.

Branch-turn upper bound:

`sum(round_depth over rounds) * n_branches = max_steps * n_branches`

Example:

- `max_steps=15`, `depth=3`, `n_branches=3` -> `5` rounds and `45` branch-step calls.
- `max_steps=11`, `depth=2`, `n_branches=3` -> `6` rounds, with final round depth `1`.

## 5) Data Contracts

```python
@dataclass
class TrajectoryStep:
    turn_count: int
    screenshot: bytes          # captured before action execution
    action_code: str           # raw action string from predict()
    plan: str                  # from worker info
    reflection: Optional[str]  # from worker info


@dataclass
class Trajectory:
    branch_id: int
    initial_screenshot: Optional[bytes]
    steps: List[TrajectoryStep]
    final_screenshot: Optional[bytes]
    is_done: bool
    is_failed: bool
```

Selection input keeps full fidelity; no data is dropped at collection time.

## 6) Component Responsibilities

### 6.1 `BranchAgent(AgentS3)`

Adds one method: `clone()`.

`clone()` must not deep-copy live runtime clients. It must:

1. Construct a fresh `BranchAgent` using the same init params.
2. Deep-copy only safe conversational state.
3. Return clone with VM/env bindings intentionally detached.

Safe to deep copy (examples):

- executor message histories and counters.
- executor history/reflection/screenshot buffers.
- grounding notes and task instruction text.
- engine parameter dictionaries and scalar config flags.

Must be rebuilt (examples):

- `LMMAgent.engine` objects and provider client sessions.
- grounding model clients and code-agent internals.
- any env/controller/runtime transport object.

Must be reattached per branch after clone:

- `grounding_agent.env`
- `grounding_agent.obs`
- `grounding_agent.last_code_agent_result` (default `None` until produced in that branch)

#### 6.1.1 Clone Strategy

Treat cloning as reconstruction plus state transplant, not object graph duplication.

- Reconstruction creates a fresh branch shell with fresh engines/clients.
- State transplant copies only branch-safe memory (conversation/history/plans/notes).
- Runtime bindings are detached and reattached by the orchestrator.

#### 6.1.2 State Transfer Map

Copy (deep copy):

- `executor.generator_agent.messages`
- `executor.reflection_agent.messages`
- `executor.generator_agent.system_prompt`
- `executor.reflection_agent.system_prompt`
- `executor.turn_count`
- `executor.worker_history`
- `executor.reflections`
- `executor.screenshot_inputs`
- `executor.cost_this_turn`
- `executor.max_trajectory_length`
- `executor.enable_reflection`
- `executor.temperature`
- `executor.use_thinking`
- `grounding_agent.notes`
- `grounding_agent.current_task_instruction`
- engine parameter dicts used to initialize executor and grounding modules

Rebuild (never copy by reference):

- all `LMMAgent.engine` instances
- grounding model clients
- code-agent runtime objects
- env/controller/transport handles

Reset on clone return:

- `grounding_agent.env = None`
- `grounding_agent.obs = None`
- `grounding_agent.last_code_agent_result = None`

#### 6.1.3 BranchAgent.clone() Pseudocode

```python
from copy import deepcopy


class BranchAgent(AgentS3):
    def __init__(
        self,
        ...,
        worker_engine_params,
        grounding_agent_factory,
        grounding_agent_factory_kwargs,
        platform,
        ...,
    ):
        grounding_agent = grounding_agent_factory(**grounding_agent_factory_kwargs)
        super().__init__(..., worker_engine_params, grounding_agent, platform, ...)

        self._clone_init = {
            "worker_engine_params": deepcopy(worker_engine_params),
            "grounding_agent_factory": grounding_agent_factory,
            "grounding_agent_factory_kwargs": deepcopy(grounding_agent_factory_kwargs),
            "platform": platform,
            "max_trajectory_length": self.executor.max_trajectory_length,
            "enable_reflection": self.executor.enable_reflection,
            # include any other AgentS3 init args used in your integration
        }

    def clone(self) -> "BranchAgent":
        cloned = BranchAgent(**deepcopy(self._clone_init))

        cloned.executor.generator_agent.messages = deepcopy(
            self.executor.generator_agent.messages
        )
        cloned.executor.reflection_agent.messages = deepcopy(
            self.executor.reflection_agent.messages
        )
        cloned.executor.generator_agent.system_prompt = deepcopy(
            self.executor.generator_agent.system_prompt
        )
        cloned.executor.reflection_agent.system_prompt = deepcopy(
            self.executor.reflection_agent.system_prompt
        )
        cloned.executor.turn_count = self.executor.turn_count
        cloned.executor.worker_history = deepcopy(self.executor.worker_history)
        cloned.executor.reflections = deepcopy(self.executor.reflections)
        cloned.executor.screenshot_inputs = deepcopy(self.executor.screenshot_inputs)
        cloned.executor.cost_this_turn = self.executor.cost_this_turn
        cloned.executor.max_trajectory_length = self.executor.max_trajectory_length
        cloned.executor.enable_reflection = self.executor.enable_reflection
        cloned.executor.temperature = self.executor.temperature
        cloned.executor.use_thinking = self.executor.use_thinking

        cloned.grounding_agent.notes = deepcopy(self.grounding_agent.notes)
        cloned.grounding_agent.current_task_instruction = deepcopy(
            self.grounding_agent.current_task_instruction
        )

        cloned.grounding_agent.env = None
        cloned.grounding_agent.obs = None
        cloned.grounding_agent.last_code_agent_result = None

        assert cloned is not self
        assert cloned.executor is not self.executor
        assert cloned.grounding_agent is not self.grounding_agent
        assert (
            cloned.executor.generator_agent.messages
            is not self.executor.generator_agent.messages
        )

        return cloned
```

#### 6.1.4 Orchestrator Rebind Pseudocode

```python
def expand_from_winner(vm_interface, master_agent, winner_handle, n_branches):
    branch_clones = [master_agent.clone() for _ in range(n_branches - 1)]
    vm_clones = vm_interface.clone_vm(winner_handle, n_branches - 1)

    branches = [master_agent] + branch_clones
    handles = [winner_handle] + vm_clones

    for i in range(n_branches):
        bind_vm_to_agent(vm_interface, branches[i], handles[i], branch_id=i)

    return branches, handles


def bind_vm_to_agent(vm_interface, branch, handle, branch_id):
    # Adapter-specific env must expose `controller` for call_code_agent.
    branch_env = vm_interface.make_branch_env(handle)
    assert hasattr(branch_env, "controller")

    branch.grounding_agent.env = branch_env
    branch.grounding_agent.obs = vm_interface.get_observation(handle)
    branch.grounding_agent.last_code_agent_result = None
    branch.branch_id = branch_id
```

Implementation note:

- If cloning logic grows, centralize field copy in `_copy_safe_state(src, dst)` to keep the whitelist explicit and testable.

### 6.2 `VMInterface`

Abstract interface; methods remain stubs until concrete backend exists.

```python
@dataclass
class VMHandle:
    vm_id: str


class VMInterface:
    def spawn_vms(self, n: int) -> List[VMHandle]: ...
    def clone_vm(self, handle: VMHandle, n: int) -> List[VMHandle]: ...
    def make_branch_env(self, handle: VMHandle): ...
    def get_observation(self, handle: VMHandle) -> Dict: ...
    def step(self, handle: VMHandle, action_code: str) -> Tuple[Dict, float, bool, Dict]: ...
    def shutdown_vms(self, handles: List[VMHandle]) -> None: ...
```

Semantic contract:

- `spawn_vms(1)` seeds round 0.
- `clone_vm(handle, n)` returns only the `n` new clone handles.
- `clone_vm(handle, 0)` is valid and must return `[]`.
- source handle remains valid/alive after cloning.
- VM handle identity is stable and independent of per-round `branch_id` indexing.
- `make_branch_env(handle)` returns an env proxy with a `controller` attribute.
- `step(...)` mirrors `env.step(...)` shape used in `osworld_setup/s3/lib_run_single.py`.

### 6.3 `ToTAgent`

Independent selector model (separate engine params from worker).

Input:

- Task instruction.
- Per-branch text summary across all collected steps.
- Per-branch initial and final screenshots.

Output format:

```json
{"selected_branch": <int>}
```

Parser behavior:

- Validate that output is a 1-based trajectory number in `[1, n_branches]`.
- When adapting `ComparativeJudge` answers, normalize that 1-based answer to a 0-based branch index exactly once.
- Retry parsing/selection up to a bounded retry count.
- Treat parser/selector exceptions as invalid attempts and retry.
- If still invalid, choose a random valid index.

Reuse-first guidance:

- Prefer wrapping `ComparativeJudge` in `gui_agents/s3/bbon/comparative_judge.py`.
- Add a thin adapter that converts `ComparativeJudge.judge(...)` output to a 0-based branch index.
- Reuse `PROCEDURAL_MEMORY.VLM_EVALUATOR_PROMPT_COMPARATIVE_BASELINE`.
- Reuse `THOUGHTS_ANSWER_TAG_FORMATTER` and `INTEGER_ANSWER_FORMATTER`.

### 6.4 `ParallelOrchestrator`

Main coordinator that owns master agent evolution and VM lifecycle.

Constructor parameters use factory-based grounding reconstruction so clones can build fresh grounding runtimes while preserving state transplant boundaries.

`run(instruction)` returns the final selected trajectory.

```python
class ParallelOrchestrator:
    def __init__(
        self,
        n_branches: int,
        depth: int,
        max_steps: int,
        tot_engine_params: Dict,
        worker_engine_params: Dict,
        grounding_agent_factory,
        grounding_agent_factory_kwargs: Dict,
        platform: str,
        max_trajectory_length: int = 8,
        enable_reflection: bool = True,
        vm_interface: VMInterface = None,
    ): ...
```

Concurrency requirements:

- Execute branch rollouts with a bounded executor (`max_workers = n_branches`).
- Preserve deterministic indexing (`trajectories[i]` corresponds to branch `i`).
- Keep branch state isolated: one `BranchAgent` instance and one VM handle per worker.
- `VMInterface` operations must be safe for concurrent calls across different handles.
- `_run_branch` must detect terminal actions via exact normalized match (`DONE`/`FAIL`), not substring checks.
- Branch exceptions are isolated per branch and converted into failed trajectories; other branches continue and selection still runs.
- VM cleanup must be exception-safe: loser VMs are always shutdown and final winner VM is shutdown in outer `finally`.
- Terminal status is action-driven (`DONE`/`FAIL`); backend `env_done` is telemetry and not a selector override.

## 7) Completion and Failure Semantics

- Every branch has a per-round budget of `round_depth` turns, where `round_depth <= depth`.
- If a branch emits `DONE` or `FAIL` at step `k < round_depth`, that branch becomes terminal for the rest of the round.
- `DONE`/`FAIL` are real actions and are executed exactly once when emitted.
- Terminal branches do not call `predict()` or `step()` again in that round.
- Remaining branches continue normally until they finish their own budget or become terminal.
- Branches execute concurrently, then synchronize at a round barrier.
- Selection always runs, even if some branches emit `DONE` or `FAIL` earlier.
- Implementations may pad terminal trajectories to fixed length for logging/serialization, but those padded entries must be no-op placeholders (no VM/model side effects).
- Round termination decision is based on the selected trajectory's final status.
- Episode exits when selected trajectory is done/failed or hard `max_steps` budget is exhausted.

## 8) Non-Goals

- VM provider implementation details (snapshot backend, networking, orchestration infra).
- Changes to S3 grounding internals or coordinate resolution logic.
- Changes to S3 code-agent budgeting behavior.
- Multi-host distributed scheduling beyond single-process branch execution.

## 9) Intended File Layout

```text
gui_agents/s3_parallel/
  parallel_design.md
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

## 10) Implementation Reuse Map

- `BranchAgent.predict` reuses `AgentS3.predict` and `executor.generate_next_action` as-is.
- Clone state source of truth is `AgentS3.executor` (not `worker`).
- Terminal tokens are produced by `OSWorldACI.done()` and `OSWorldACI.fail()` returning `DONE` and `FAIL`.
- ToT selection should start from `ComparativeJudge` + existing parser/formatter stack, with 1-based trajectory numbering at the selector boundary.
- VM action stepping should mirror `env.step(...)` shape from `osworld_setup/s3/lib_run_single.py`.
