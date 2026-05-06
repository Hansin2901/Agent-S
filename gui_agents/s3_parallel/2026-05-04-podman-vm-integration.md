# Podman VM Backend Integration — Context Document

> **Audience:** A future implementing agent who will wire a Podman-based VM backend into `gui_agents/s3_parallel/`. This is a **scoping / context document**, not a task checklist. It tells the implementer what the s3_parallel side already expects, what data it needs from Podman, and what assumptions it currently makes — so the implementer can verify those assumptions against the actual Podman implementation and decide where to bend each side.

**Status:** Pre-implementation context.
**Owner of the Podman side:** Out of scope for this repo. The Podman setup (image build, cloning logic, networking, snapshot strategy) is being done **separately** and already does most of the heavy lifting (cloning especially). This doc treats the Podman side as a black box that exposes some API/CLI we will call into.
**Owner of the Agent-S side (this doc):** the s3_parallel orchestrator and its `VMInterface` abstraction (`gui_agents/s3_parallel/agents/vm_interface.py`).

---

## 1) What we are trying to do, in plain terms

`s3_parallel` is a Tree-of-Thoughts (ToT) layer on top of the existing AgentS3 worker. Per round it:

1. Takes the current winning agent state + winning VM.
2. Forks `N-1` extra (agent, VM) pairs by **cloning** both the agent's in-memory state and the VM's runtime state.
3. Runs all `N` branches concurrently for `round_depth` steps each.
4. Picks one winner trajectory.
5. Shuts down the loser VMs; the winner VM persists into the next round.

The orchestrator code that does this already exists and is provider-agnostic:

- `gui_agents/s3_parallel/agents/parallel_orchestrator.py` — coordinator
- `gui_agents/s3_parallel/agents/vm_interface.py` — the **abstract interface** the orchestrator talks to (pure ABC, no concrete backend yet)
- `gui_agents/s3_parallel/agents/branch_agent.py` — agent that supports `clone()`
- `gui_agents/s3_parallel/agents/tot_agent.py` — comparative selector

Today the only concrete VM provider in this repo is OSWorld's `DesktopEnv` (used in single-rollout runs through `osworld_setup/s3/run_local.py`). Multi-VM parallelism in `osworld_setup/s3/run_parallel*.py` is "N independent rollouts on N completely separate VMs", **not** branch-cloning. The `s3_parallel` orchestrator is the first thing in this repo that requires a VM backend with **runtime cloning**.

Podman has been chosen as that backend because the separate Podman implementation already provides fast clone-from-running-state semantics (CoW filesystem + snapshot + new networked instance) which we don't have to reimplement.

The integration job is therefore: **write a `PodmanVMInterface(VMInterface)` that implements the six abstract methods by talking to the Podman side, and plumb it through whichever runner script is going to invoke `ParallelOrchestrator`.**

---

## 2) The contract `s3_parallel` expects from any VM backend

This is the canonical surface. Anything Podman exposes must compose to satisfy this. The abstract definition lives in `gui_agents/s3_parallel/agents/vm_interface.py` (currently 30 lines, all `...`):

```python
@dataclass(frozen=True)
class VMHandle:
    vm_id: str

class VMInterface(abc.ABC):
    def spawn_vms(self, n: int) -> List[VMHandle]: ...
    def clone_vm(self, handle: VMHandle, n: int) -> List[VMHandle]: ...
    def make_branch_env(self, handle: VMHandle): ...   # must expose .controller
    def get_observation(self, handle: VMHandle) -> Dict: ...
    def step(self, handle: VMHandle, action_code: str) -> Tuple[Dict, float, bool, Dict]: ...
    def shutdown_vms(self, handles: List[VMHandle]) -> None: ...
```

### 2.1 Method-by-method semantics

The semantics are pinned by `gui_agents/s3_parallel/parallel_design.md` §6.2 plus how the orchestrator actually uses them. Reproduced precisely so the implementer can compare with whatever Podman exposes:

1. **`spawn_vms(n) -> List[VMHandle]`** — Round 0 seeding. Orchestrator currently only ever calls this with `n=1` (see `parallel_orchestrator.py:191`). Implementations must still accept arbitrary `n` per the spec, but `n>1` is not exercised today.

2. **`clone_vm(handle, n) -> List[VMHandle]`** — The hot path. Returns **only the `n` new clones**, not including the source. Source handle remains alive and valid. `n=0` must return `[]`. Every clone must be a runtime-equivalent copy of the source at the moment of the call (see §3 for what "runtime-equivalent" means here).

3. **`make_branch_env(handle)`** — Returns an env-like object that gets assigned to `branch.grounding_agent.env`. **It must expose a `.controller` attribute** because some grounding code paths call `agent.env.controller.<thing>` (see `make_branch_env`'s assertion in the design doc and the call sites in `gui_agents/s3` grounding/code-agent layers). For the OSWorld backend, that controller is `desktop_env.controllers.python.PythonController`. For Podman we can either (a) wrap the same `PythonController` against the Podman container's exposed HTTP server, or (b) provide a duck-typed substitute. **(a) is strongly preferred** — see §4.

4. **`get_observation(handle) -> Dict`** — Must include at least `"screenshot"` (PNG bytes). The orchestrator uses `current_obs["screenshot"]` directly (see `parallel_orchestrator.py:112,125,133,144`). Other keys (`accessibility_tree`, `terminal`, `instruction`) are tolerated and consumed downstream by AgentS3 only when configured. For first integration, **screenshot-only is sufficient** if we keep `observation_type=screenshot`.

5. **`step(handle, action_code) -> (obs, reward, done, info)`** — Mirrors `desktop_env.DesktopEnv.step(...)` from OSWorld. `action_code` is a raw string (typically a `pyautogui`-style snippet, or one of the special tokens `WAIT` / `DONE` / `FAIL`). Must return a 4-tuple with the same shape OSWorld returns. The orchestrator ignores `reward`, `env_done`, and `info` for selection (it only relies on agent-emitted `DONE` / `FAIL` strings), so they may be stub values for the Podman backend, but the **tuple shape and obs `screenshot` key are required**.

6. **`shutdown_vms(handles)`** — Idempotent batched shutdown. Called for losers each round and for the final winner in the outer `finally`. Must tolerate already-dead handles without raising.

### 2.2 Concurrency contract

- The orchestrator runs `n_branches` branches in parallel using a `ThreadPoolExecutor` (`parallel_orchestrator.py:227`). Each thread calls `get_observation`, `step`, and `make_branch_env` against **different** handles. **`VMInterface` must be safe under concurrent calls when the handles differ.** Concurrent calls against the *same* handle are not required.
- `clone_vm` and `shutdown_vms` are called from the main thread, never concurrently with branch step loops on the same handle.
- A per-round `branch_round_timeout` (default 300s) wraps the rollouts. If a branch hangs, the orchestrator cancels its future and constructs a synthetic failed trajectory; the VM may still be alive when `shutdown_vms` is called. The Podman backend must not deadlock if `step` on a stuck container is interrupted — make `step` itself bounded (deadline / timeout).

### 2.3 Identity / lifecycle invariants

- `VMHandle.vm_id` is opaque to the orchestrator. The Podman side may put whatever string identifier it wants there (container ID, name, UUID, "session_42_clone_3"). Equality/hashing is by `vm_id` (the dataclass is `frozen=True`).
- A handle must remain valid from `spawn_vms` / `clone_vm` until `shutdown_vms` is called for it. Handle identity is independent of the per-round `branch_id` (which is just a list index, 0..n_branches-1, and changes between rounds).

---

## 3) What "clone" must mean, and what we are assuming Podman gives us

The orchestrator's correctness hinges on this. From `parallel_design.md` §2:

> Important invariant: branching is snapshot cloning, not reset.
> - `env.reset()` is not part of branch fan-out.
> - `clone_vm(source, k)` must produce exact runtime copies of `source`.
> - Winner VM persists between rounds and becomes the next cloning source.

Concretely, when the agent in branch 0 has just finished step 3 of a task — open files, in-progress dialogs, mounted apps, mid-typed text in a search box, scrolled position, clipboard, env vars, running daemons — `clone_vm` must give us `N-1` more VMs that all see **exactly that state** and can each independently diverge from there. Reverting to a clean snapshot is wrong. Restarting from `init_state` is wrong.

### 3.1 What we assume Podman delivers (TO BE VERIFIED)

The implementing agent must check each of these against the actual Podman implementation and either confirm or flag-and-adjust:

- **A1. Live cloning is supported.** The Podman side can take a running container (or a paused-then-resumed container) and produce N siblings whose application state matches at the moment of the call.
- **A2. Cloning is fast enough.** Per-round cloning latency for `N=3..5` is acceptable inside `branch_round_timeout=300s`. (Order-of-magnitude target: low single-digit seconds per clone, parallelizable.)
- **A3. Each clone has its own network identity.** Each clone gets its own reachable IP and/or its own host-side port mapping for the OSWorld in-VM server. No two clones can share the OSWorld server endpoint.
- **A4. Clones are isolated after the fork point.** Filesystem changes in one clone do not bleed into siblings or into the source. (CoW per-clone overlay or full copy is fine; shared writable mounts are not.)
- **A5. The OSWorld in-VM server (or equivalent) is reachable in each clone.** That server is what `PythonController` talks HTTP to today. Without it, screenshot capture and action execution don't work.
- **A6. There is a "ready" signal we can wait on per clone.** Either an HTTP health endpoint on the in-VM server, or a Podman-side callback, or a deterministic startup time we can sleep past. The current OSWorld code relies on a long fixed `time.sleep(60)` after `env.reset()` (see `osworld_setup/s3/lib_run_single.py:83`) — for clones we cannot afford that, since cloning happens once per round and we are trying to keep round latency low.
- **A7. Source survives the clone.** After cloning, the original container is unchanged and continues to serve as branch 0 of the round.
- **A8. Shutdown is durable.** `shutdown_vms` actually frees the host resources (disk overlay, ports, RAM) and returns within a bounded time even if the container is wedged.

If any of A1–A8 doesn't hold, **flag it explicitly in the implementation PR** rather than papering over it — these are correctness/perf load-bearing for the orchestrator.

### 3.2 What we will NOT ask Podman to do

- No "reset to snapshot" semantics during a round. (Between tasks is a different question, and is handled by the runner script, not by `VMInterface`.)
- No coordinated cross-clone ordering. Branches are independent; clones never communicate.
- No persistence across the whole run beyond the natural single-winner chain.

---

## 4) Information / data we need from the Podman side

These are the concrete fields the implementing agent must extract from the Podman setup. Some will be returned by Podman APIs; some are configuration; some need to be agreed on between sides.

### 4.1 Per-handle (per running container) — required

For every container we have a handle on, we need to know:

| Field | Purpose | Likely source |
|---|---|---|
| Container identifier (string) | Goes into `VMHandle.vm_id`; used for shutdown calls and logging | `podman ps` / clone API response |
| Reachable host or container IP | Pointed at by `PythonController(vm_ip=...)` | `podman inspect` / Podman side's clone API |
| OSWorld server port (default 5000 in OSWorld today) | `PythonController(server_port=...)` | Podman side's port mapping |
| Chromium debug port (default 9222) | Used by `SetupController` for browser-state setup | Podman side's port mapping |
| VNC port (default 8006) | Optional; only needed if we keep `headless=False` style displays | Podman side's port mapping |
| VLC port (default 8080) | Optional; only needed for media-related evaluators | Podman side's port mapping |
| Ready signal (callable or timeout) | So we don't hit `PythonController` before the in-VM server accepts connections | Health endpoint on Podman side, ideally HTTP 200 from `http://<ip>:<server_port>/screenshot` or equivalent |

**Minimum viable subset** for first integration (screenshot-only observation, no a11y, no proxy, no media evaluators): `vm_id`, `vm_ip`, `server_port`, ready signal. Everything else can be optional initially.

### 4.2 Per-clone-call — required

When we call `clone_vm(source, n)`, the Podman side should be able to:

- Accept the source container's identifier (from a previous `VMHandle`).
- Accept `n`.
- Return a list of `n` new container records, each populated with the §4.1 fields.
- Do this without invalidating the source.

This is the single most important integration point. The cleanest API shape would be a single function call that the `PodmanVMInterface.clone_vm` implementation can invoke directly — e.g., a Python function in the Podman package, or an HTTP endpoint on a local Podman manager service. **Specify what that call looks like as part of the implementation work.**

### 4.3 Per-spawn — required

`spawn_vms(1)` at round 0 needs the Podman side to start a fresh container from the base image at the desired snapshot/state ("init_state" equivalent), wait for ready, and return one populated handle. The same fields as §4.1 apply.

### 4.4 Configuration — required

These are not per-handle, they are run-level. The runner script will need to know them and pass them to `PodmanVMInterface.__init__`:

- Base image identifier (Podman image name and tag).
- Where the Podman manager is reachable (if it's a separate process), or how to import its Python module (if it's a library).
- Resource sizing per container (CPU, RAM, disk overlay) — for capacity planning when N branches run concurrently.
- Path or registry for any task-specific files the Podman side needs to mount (cache dir, evaluator artifacts) — `desktop_env.DesktopEnv` mounts a `cache_dir` and feeds task configs in via a setup controller; clarify whether the Podman side replicates that or whether we drive it from outside.

### 4.5 Stuff we might or might not need (clarify with Podman side)

- Whether the Podman side handles `task_config`-driven environment setup (proxy, pre-installed files, browser bookmarks) or whether we keep doing that from Agent-S using the OSWorld `SetupController`. **Working assumption:** SetupController-style setup runs once on the source VM at task start, and the resulting state is what gets cloned. If Podman wants to own that, the contract changes.
- Whether `is_environment_used` (OSWorld concept of "do I need to revert?") has an analog. **Working assumption:** we never call `reset` mid-task, so this is moot inside a single task; between tasks the runner script tears the source container down and creates a new one.
- Recording / video capture. OSWorld supports `start_recording` / `end_recording` via `env.controller`. **Working assumption:** not needed for the parallel branches (only the winner trajectory matters, and even there it's optional).

---

## 5) Where the integration plugs in (concrete files & lines)

### 5.1 Implement: `PodmanVMInterface`

New file (suggested): `gui_agents/s3_parallel/agents/podman_vm_interface.py`.

It must subclass `gui_agents.s3_parallel.agents.vm_interface.VMInterface` and implement all six methods. Internal state typically includes:

- A reference to the Podman client/manager (Python lib, gRPC client, HTTP client — depends on what the Podman side exposes).
- A `dict[str, _PodmanRecord]` keyed by `vm_id`, where `_PodmanRecord` carries `vm_ip`, `server_port`, ports, and any cached `PythonController` instance.
- A lock around the records dict if the Podman client is not thread-safe.

`make_branch_env(handle)` should return a small adapter object roughly shaped like:

```python
class _PodmanBranchEnv:
    def __init__(self, controller, ...):
        self.controller = controller   # PythonController instance, REQUIRED attribute
        # plus whatever else grounding code expects via duck typing
```

Reuse `desktop_env.controllers.python.PythonController` if at all possible — that's the path of least resistance for keeping `gui_agents/s3` grounding code untouched. Importing it from the OSWorld package (`/home/hansin/projects/CUA/OSWorld/desktop_env/controllers/python.py`) requires that OSWorld is on `PYTHONPATH`, which is already the case in this repo's runner scripts.

### 5.2 Wire it: a runner script

Pattern to mirror: `osworld_setup/s3/run_parallel.py` (VMware) and `osworld_setup/s3/run_parallel_docker.py` (Docker). These scripts both **fork N independent rollouts**, which is *not* what s3_parallel needs. A new script is required because s3_parallel runs **one rollout that internally branches**. The runner script's job here is much smaller:

- Parse args, build engine_params, build grounding factory, build `worker_engine_params`.
- Construct `PodmanVMInterface(...)` with whatever Podman config is needed.
- Construct `ParallelOrchestrator(... vm_interface=podman_vm_interface)` from `gui_agents/s3_parallel/agents/parallel_orchestrator.py`.
- For each task in the test meta JSON, call `orchestrator.run(instruction)` and persist the returned `Trajectory` (screenshots, actions, plans, reflections) into a result directory, plus emit `result.txt`.
- The same `.rollout_progress.json` heartbeat protocol used elsewhere (`run_local.py:_safe_write_rollout_progress`) is nice-to-have but not required for first integration.

Open question for the implementer: do we want **N fully independent s3_parallel rollouts in parallel** (i.e., wrap this Podman runner the way `run_parallel_docker.py` wraps `run_local.py`), or just **1 rollout at a time** with branch-level parallelism only? **Default assumption: 1 rollout at a time.** Multiplying by an outer parallelism layer is a separate, optional concern.

### 5.3 Likely-unchanged code

- `gui_agents/s3_parallel/agents/parallel_orchestrator.py` — should not need changes. If Podman forces a change here, that's a sign the abstraction is leaking and we should rethink.
- `gui_agents/s3_parallel/agents/branch_agent.py` — should not need changes.
- `gui_agents/s3_parallel/agents/tot_agent.py` — independent of VM backend.
- `gui_agents/s3/**` — must remain untouched per `parallel_design.md` scope rules.
- `osworld_setup/s3/run_local.py`, `run_parallel.py`, `run_parallel_docker.py` — untouched. Add a *new* script alongside them.

### 5.4 Possibly-needs-changes code

- `gui_agents/s3_parallel/agents/vm_interface.py` — only if we discover the abstract surface needs an extra method (e.g., `wait_until_ready(handle)` if the Podman side can't make `spawn_vms` / `clone_vm` synchronous-on-ready). Prefer keeping such waiting *inside* the impl and not changing the ABC.
- `gui_agents/s3_parallel/agents/parallel_orchestrator.py:bind_vm_to_agent` — currently does `branch.grounding_agent.env = vm_interface.make_branch_env(handle)`. If the Podman env adapter needs richer setup (e.g., per-branch logger), bind-time injection happens here.

---

## 6) What can change on the Podman side vs. what cannot

The user has stated explicitly that the Podman side "is a separate special implementation," that it already does the cloning automatically, and that **we may request modifications to make it match the abstraction below**. Use that latitude when it's cheaper than reshaping the Agent-S side.

### 6.1 Should be requested from the Podman side

- A clear function/RPC to **clone N from a running source** that returns N populated records (§4.1 fields).
- A clear function/RPC to **spawn 1 fresh** with the same record shape.
- A clear function/RPC to **shutdown a list of containers** and reclaim resources.
- A **synchronous "is ready" path** (either built into spawn/clone, or as a separate poll). Fixed-sleep workarounds inside `PodmanVMInterface` are acceptable as a fallback but should be loud and time-boxed.
- Ports for the OSWorld in-VM HTTP server and (if we keep them) Chromium / VNC / VLC ports — discoverable per container.

### 6.2 Cannot change on the s3_parallel side

- The six-method `VMInterface` shape is canonical (`parallel_design.md` §6.2). Adding methods is a design change, not an integration change.
- The expectation that `branch.grounding_agent.env.controller` works.
- The expectation that `step` returns `(obs_dict, reward, done, info)` and that `obs_dict["screenshot"]` is bytes.
- The expectation that `clone_vm(handle, 0)` returns `[]` and that the source remains valid.

### 6.3 Could change on either side, decide based on effort

- Whether `PythonController` is reused or replaced by a Podman-native shim. (Reusing it is preferred.)
- How task setup (mount cache, set env, install fixtures) is divided between Agent-S `SetupController` and Podman-side image baking.
- How heartbeats / progress files are emitted (s3_parallel doesn't have a built-in progress protocol yet — `osworld_setup/s3/run_local.py` does, but we are not invoking that file).

---

## 7) Observation-shape sanity check

The orchestrator code dereferences `current_obs["screenshot"]` directly. AgentS3's `predict(instruction, obs)` is more flexible but in the existing repo `obs` always comes from `DesktopEnv._get_obs()` which returns:

```python
{
  "screenshot": <PNG bytes>,
  "accessibility_tree": <str | None>,
  "terminal": <str | None>,
  "instruction": <str | None>,
}
```

Source: `OSWorld/desktop_env/desktop_env.py:306-314`.

For first integration, returning a dict with **only `"screenshot"` set to PNG bytes** is sufficient as long as we run with `observation_type="screenshot"` (the default in `run_parallel_docker.py` is `screenshot_a11y_tree`, the default in `run_parallel.py` is `screenshot` — pick `screenshot` unless we have a11y in the Podman in-VM server already). If we eventually want a11y, the Podman in-VM server needs to expose the equivalent of `controller.get_accessibility_tree()`.

---

## 8) Action-string sanity check

Actions emitted by the agent (`AgentS3.predict` returns `[action_str]`) are *executed by* `PythonController` against the in-VM server today. The action language is `pyautogui` Python source plus three special tokens:

- `WAIT` — pause for `pause` seconds (default 2).
- `DONE` — terminal success token.
- `FAIL` — terminal failure token.

`DONE` and `FAIL` are also detected by the orchestrator itself (`_parse_terminal_action` in `parallel_orchestrator.py:61-67`), so even if `step` is a no-op for those tokens on the Podman side, terminal handling still works. For Podman the implementer should:

- Forward `pyautogui` action strings to the in-VM server identically to OSWorld's `PythonController.execute_python_command(...)` path (this is what makes "reuse `PythonController`" the cheapest option).
- Special-case `WAIT` / `DONE` / `FAIL` the way `DesktopEnv.step` does (`OSWorld/desktop_env/desktop_env.py:397+`).

---

## 9) Open questions for the implementing agent to answer up front

Before writing `PodmanVMInterface`, the implementer should be able to answer all of these by reading the Podman side's code/docs:

1. What is the public entry point for "clone a running container N times" on the Podman side? Function signature, return shape, error modes, timeout behavior.
2. What is the public entry point for "spawn one fresh from base image"?
3. How does the implementer get `(ip, server_port, chromium_port, vnc_port, vlc_port)` for a given container? Are they returned at create-time, or do they need to be looked up?
4. Is there a ready/health endpoint? How is it polled? What is the typical and worst-case time-to-ready?
5. What is the shutdown call? Is it idempotent? Does it block on resource reclaim?
6. Where does the OSWorld in-VM server come from inside the Podman image? Is it the same `desktop_env/server` codebase? If yes, `PythonController` should Just Work.
7. What is the resource footprint per container? (informs how high we can push `n_branches`)
8. Does the Podman side own task-setup-time mutations (proxy, pre-installed files), or does the existing `SetupController` need to run against the Podman container before the round-0 fan-out?
9. Does cloning preserve the in-VM server's state (open sockets, in-flight HTTP connections) cleanly, or do we need a `controller.reconnect()` style step on each clone? The `_PodmanBranchEnv.controller` instance can be created lazily on first `make_branch_env` call to dodge this.

---

## 10) Out of scope for this integration

- Replacing `osworld_setup/s3/run_local.py` or the existing parallel runners.
- Adding a Podman provider into OSWorld's `desktop_env/providers/` tree. (We could do that later as a way of getting `--provider_name podman` in `run_local.py`, but it's a different design and not required for s3_parallel.)
- Adding cross-task parallelism on top of the Podman s3_parallel runner.
- Recording, memory profiling, latency profiling. The existing `HostMemorySampler` and latency profiler in `run_local.py` are not part of `ParallelOrchestrator`'s flow; if we want them on the Podman runner, that's a separate feature.

---

## 11) TL;DR for the implementing agent

1. Read `gui_agents/s3_parallel/parallel_design.md` end to end (it's the canonical spec; this doc cites its line items).
2. Read `gui_agents/s3_parallel/agents/parallel_orchestrator.py` and trace exactly how every `vm_interface.*` call is made — that's your real contract.
3. Go to the Podman side and answer the nine questions in §9.
4. Write `gui_agents/s3_parallel/agents/podman_vm_interface.py` implementing `VMInterface`. Reuse OSWorld's `PythonController` if at all possible.
5. Write a thin runner that builds engine params + grounding factory + `PodmanVMInterface` + `ParallelOrchestrator` and loops over a test meta JSON.
6. Validate end-to-end on a single tiny task (`test_one_no_browser.json` style) with `n_branches=2`, `depth=2`, `max_steps=4` before scaling up.
7. Flag every assumption from §3.1 that the Podman side does **not** in fact satisfy, and propose the smaller of "change Podman" vs "change `PodmanVMInterface`" to close the gap.
