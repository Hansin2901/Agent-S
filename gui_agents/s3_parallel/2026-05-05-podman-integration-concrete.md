# Podman VM Backend — Concrete Integration Plan

> Companion to `gui_agents/s3_parallel/2026-05-04-podman-vm-integration.md`
> (the abstract context doc) and `gui_agents/s3_parallel/parallel_design.md`
> (the canonical orchestrator spec).
>
> **This doc is intentionally self-contained:** every code snippet, file path,
> port number, command-line flag, and CRIU/podman gotcha that the implementer
> would otherwise have to fetch is reproduced inline. An implementing agent
> should be able to read this file end-to-end and start writing code without
> re-exploring the GTA, OSWorld, podman, criu, or webtop-kde repos.
>
> When code is reproduced from another repo, the source path is given so the
> implementer can confirm it hasn't drifted before relying on it.

---

## Table of contents

1. **Part 1** — How GTA integrates podman, in plain terms.
2. **Part 2** — Hiccups recovered from git history (`os4agent` `criu_integration_v2`).
3. **Part 3** — Mapping GTA's choices onto `webtop-kde:osworld`.
4. **Part 4** — The contract `s3_parallel` expects (reproduced inline).
5. **Part 5** — Container-side configuration we depend on (reproduced inline).
6. **Part 6** — `PodmanVMInterface` implementation skeleton (paste-and-tweak).
7. **Part 7** — Runner script (`run_parallel_podman.py`) skeleton.
8. **Part 8** — Verification ladder (six rungs, each with concrete commands).
9. **Part 9** — Open questions (must answer before coding).
10. **Part 10** — Repo / branch / SHA pinning, host prerequisites.

---

## Part 1 — How GTA integrates podman, in plain terms

### 1.1 The shape they chose

GTA's container is **deliberately the simplest possible CRIU target**. From
`os4agent/agents/gta/Dockerfile:18-21`:

```dockerfile
# CRIU/podman friendliness:
#   * No GPU drivers, no X11, no dbus.
#   * tini as PID 1 (clean reaping, single-process tree).
#   * No services started at build time; only the agent runs.
```

And the load-bearing line about volumes (`Dockerfile:66-69`):

```dockerfile
# Note: NO `VOLUME /workspace` directive on purpose. Anonymous volumes
# survive `podman container checkpoint --export` but collide on restore.
# Workspace lives in the writable layer; each tfork clone gets a private copy.
RUN mkdir -p /workspace
```

The entrypoint stays trivial (`Dockerfile:74-76`):

```dockerfile
ENTRYPOINT ["/usr/bin/tini","--"]
CMD ["sleep", "infinity"]
```

The README (`os4agent/agents/gta/README.md:12`) says it out loud:

> "Deliberately separate from `../../ubuntu-img/` (KDE webtop is a CRIU minefield)."

GTA is the **vehicle for validating clone correctness on a tractable
workload**; the webtop is the eventual target but proving clone math on
KDE first would have been a tarpit.

### 1.2 Agent ↔ container channel: `podman exec`, not HTTP

There is **no HTTP server in the GTA container**. The host brain
(`os4agent/agents/gta/brain.py`) drives the container via `podman exec -i`,
piping JSON on stdin and reading JSON on stdout. From `agent.py:1-21`:

```python
"""Stateless tool-sandbox CLI for GTA-Workflow tasks.

The container has no HTTP server. The host brain (brain.py) invokes this
script via `podman exec -i <name> python3 /app/agent.py`, pipes a JSON
request on stdin, reads a JSON response on stdout. One round-trip per tool
call. No listening sockets — nothing for CRIU/tfork to dump in the netns.
"""
```

`bench.py` exposes the host-side helper (`bench.py:42-43`):

```python
def pod_exec(podman: str, name: str, *args: str, stdin: str = None, t: int = 60):
    return sh(*pod(podman), "exec", "-i", name, *args, input=stdin, timeout=t)
```

This combined with `--network=none` means the container has **zero
listening sockets and zero netns state**, which is precisely what tfork v0
needs.

### 1.3 The two clone paths

`os4agent/agents/gta/podman_clone.sh` is a dispatcher. `CLONE_METHOD` is
one of `auto | tfork | ckpt`. The two implementations:

**Path A — `tfork` (`podman_clone_tfork.sh`).** Sub-second per clone using
`podman container clone --live --copies=N`. Hard prerequisites
(`podman_clone_tfork.sh:36-50`):

```bash
[[ -e /dev/vma_cherrypick ]]            # vma_cherrypick kernel module loaded
TFORK_OK="$($PODMAN info -f '{{.Host.Criu.Tfork.Supported}}')"
[[ "$TFORK_OK" == "true" ]]             # custom criu build with tfork RPC
STORAGE="$($PODMAN info -f '{{.Store.GraphDriverName}}')"
[[ "$STORAGE" == "btrfs" ]]             # path-CoW for the rootfs subvolume
SRC_NET_MODE="$($PODMAN inspect "$SRC" -f '{{.HostConfig.NetworkMode}}')"
[[ "$SRC_NET_MODE" == "none" ]]         # tfork v0 only — see Part 2 for v2
```

The `--copies=N` fan-out invocation is one CRIU call that forks the frozen
source N ways via the kernel's anon_vma chain. Branches are renamed
`<src>-br-copy0..N-1` → `<src>-br1..N` after the call:

```bash
$PODMAN container clone --live --copies "$N" "$SRC" --name "${SRC}-br"
# Now containers exist as ${SRC}-br-copy0 .. ${SRC}-br-copy${N-1}
for i in $(seq 1 "$N"); do
    $PODMAN rename "${SRC}-br-copy$((i - 1))" "${SRC}-br${i}"
done
```

**Path B — `ckpt` (`podman_clone_ckpt.sh`).** Universal fallback. Ten-plus
seconds per clone. Critical flags (`podman_clone_ckpt.sh:42-49`):

```bash
$PODMAN container checkpoint \
    --leave-running \         # keep parent alive; CRIU >=3.18 / podman >=4.7
    --file-locks \            # tolerate flock() on state.json
    --export "$CKPT" \        # tarball of process tree + memory + FS diff
    "$SRC"
# Comments above the call: --tcp-established needed when keepalive HTTP
# connections to OpenAI exist; agent recreates connections per request,
# so usually safe to skip — but include if your agent holds open TCP.
```

Restore N times with distinct names + distinct host port mappings:

```bash
for i in $(seq 1 "$N"); do
    BR_NAME="${SRC}-br${i}"
    BR_PORT=$((8080 + i))
    $PODMAN container restore --import "$CKPT" \
        --name "$BR_NAME" \
        --publish "${BR_PORT}:8080" \
        --file-locks
done
```

### 1.4 The `_quiesce_source` trick (must replicate)

`bench.py:62-72`:

```python
def _quiesce_source(podman: str, src: str) -> None:
    """Force tini in the source to finish reaping any prior `podman exec`
    children before CRIU snapshots the task tree. Without this, tfork's
    restorer sees a vpid for an already-exited bash and the cloned
    copies fail to signal ready (a known tfork v0 limitation —
    "copies failed to signal ready").

    Sends a no-op `true` exec (creates a fresh bash that exits cleanly,
    then waits 50 ms so tini reaps it before we freeze).
    """
    pod_exec(podman, src, "true", t=5)
    time.sleep(0.05)
```

We must replicate this before every `clone_vm` call against our
osworld-server-bearing webtop, because the orchestrator's `step()` runs
HTTP through `PythonController` rather than `podman exec`, but the
`SetupController` AND any debug `podman exec` we issue during the round
will still leave transient bash subshells.

### 1.5 Forced-tfork knobs the bench uses

From `podman_clone.sh:33-46`:

```bash
case "$METHOD" in
  tfork)
    export SKIP_PREFLIGHT=1   # skip ~3 podman info/inspect calls (~450ms)
    export TFORK_INIT_ONLY=1  # tfork v0 cannot faithfully restore non-init
                              # tasks (sessioned bash with pty state);
                              # cloned children crash silently in their
                              # restorer. Drops non-init tasks; safe when
                              # state lives in the workspace fs.
    exec "$HERE/podman_clone_tfork.sh" "$@"
```

`TFORK_INIT_ONLY=1` is **essential** when the source has been driven via
`podman exec`. We must set it.

---

## Part 2 — Hiccups recovered from `os4agent` git history

The `add-gta-agent-runner` branch contains the agent + bench layer. The
actual CRIU plumbing fixes live on `origin/criu_integration_v2` (and its
squash). Reading those commits in order recovers the debugging arc.

### 2.1 Dockerfile design constraints (sticky, learned the hard way)

| Constraint | Why | Source line |
|---|---|---|
| `tini` as PID 1 | Reap exec children cleanly; single task tree | `agents/gta/Dockerfile:75` |
| No `VOLUME` directive | Anonymous volumes survive `--export` but collide on restore | `agents/gta/Dockerfile:66-69` |
| No bind mounts when cloning | "bind mounts can't be remapped on CRIU restore" | `podman_run.sh:27-28` |
| Single-process tree | tfork v0 only restores init faithfully; non-init tasks (sessioned bash, pty) crash silently | `podman_clone.sh:42-44` |
| `--network=none` for tfork v0 | Default-bridge containers fail Phase B with `Address already assigned` | `podman_clone_tfork.sh:46-48` |

### 2.2 Runtime + host gotchas

| Gotcha | Symptom | Fix |
|---|---|---|
| crun's CRIU support is "patchy across distros" | random restore failures | use `runc` (`podman_run.sh:54-58`) |
| `fs.nr_open` huge | `F_DUPFD pidfd to 536870864 failed: Too many open files` (CRIU pidfd_base overflow) | `sysctl -w fs.nr_open=1048576` |
| io_uring fds in chromium / vscode / Electron | CRIU cannot dump `anon_inode:[io_uring]` fds | `sysctl -w kernel.io_uring_disabled=2`. The `wrapped-code` env shim (`UV_USE_IO_URING=0`) is intermittent — sysctl is the reliable lever |
| in-tree conmon built without journald | container fails to start with default journald log driver | `--log-driver=k8s-file` always |

### 2.3 The tfork v0 → v2 debugging arc (commit-level)

From `git log origin/criu_integration_v2 --oneline` filtered to webtop /
clone bugs, in chronological order:

| Commit | What broke | What fixed it |
|---|---|---|
| `b205e4e` (W1) | `--copies=2` `EADDRINUSE` — all N copies tried to bind unix sockets in the same netns | canonical-id fdstore (Option 3) |
| `9243258` (W3) | N>1 with volumes needs per-copy `--external` overrides | ext-mount form fix |
| `b914bd6` | `--copies=4` PTRACE_SEIZE EPERM race | data race on `item->pid->real` fixed; 15/15 webtop `--copies=4` runs pass post-fix |
| `8047517` | "30 GiB vmalloc cliff" originally blamed on `vma_cherrypick` | actually `alloc_fdtable` driven by CRIU's `pidfd_base` cap; per-clone cgroup vmalloc 28.6 GiB → 8 KiB after fix |
| `0776c67` | tfork couldn't survive default-bridge networking | "tfork v2: network correctness across clone gens + sk-unix in-flight skip" — **opens the door to cloning bridge-networked containers**; the basis for our Shape A in §3.2 |
| `dac2c37` | Repeat-clone source-state drain (same root cause as `_quiesce_source`) | upstream fix; we still need the host-side workaround on tfork v0 |

### 2.4 Recursive clone (clone-of-clone) is **still broken** — and this hits us

Documented in `os4agent/origin/criu_integration_v2:docs/tfork_v2_recursive_clone_gap.md`
and quoted in `docs/ubuntu-webtop-e2e-test-plan.md:14-16`:

> "Recursive clone (clone of clone) hits `Can't lookup mount=130 for fd=-3
> …/tfork-bundles/<batch>/rootfs/…s6-svscan`. Tfork-restored processes
> have host-relative paths in `/proc/<pid>/maps` because the executable
> was opened pre-`pivot_root`; CRIU's mount-id lookup against the source's
> mountinfo fails."

**Workaround used in v2 webtop e2e:** the validated topology is **1 + 6
fan-out from the source**, not the originally-planned `1 → 2 → 4`
recursive shape. They issue 6 separate `--copies=1` clones from
`webtop-src`, not 2 then 4.

This matters for `s3_parallel`: `parallel_design.md` §2 says "winner VM
persists between rounds and becomes the next cloning source." Round 1's
winning clone becomes round 2's source. **Until the recursive-clone gap
is closed, we cannot use tfork to clone a clone.** Mitigation in §6.7.

### 2.5 Webtop-specific lessons (this is the gold for us)

From `os4agent/origin/criu_integration_v2:docs/ubuntu_webtop_e2e_recursive_clone_smoke.sh`
and `docs/ubuntu-webtop-e2e-test-plan.md`. Quotes inline so the
implementer doesn't need to re-fetch:

- **`/config` must be tmpfs, not the rootfs btrfs subvolume.** From the
  test plan: "the rootfs btrfs subvolume otherwise carries live unix
  sockets that CRIU can't unlink during restore." Run with
  `--tmpfs /config:size=4g --tmpfs /tmp:size=1g --tmpfs /run:size=256m`.
- **`--shm-size=2g`** — matches the upstream compose. Less and
  KDE/Plasma OOMs the SHM allocator.
- **Ready signal is `pgrep -f plasmashell`**, not just selkies init banner.
  The smoke script polls for plasmashell:
  ```bash
  for i in $(seq 1 90); do
      if sudo "$PODMAN" exec webtop-src bash -lc \
          'pgrep -f plasmashell >/dev/null' 2>/dev/null; then
          break
      fi
      sleep 1
  done
  sleep 3   # let kded/krunner settle
  ```
- **Pre-clone state seed survives.** They open a konsole + kwrite on the
  source before cloning, and clones inherit those windows. Empirical proof
  that "branch from mid-task state" works on KDE.
- **Memory at scale (post-fix, on the v2 toolchain):** 1 source + 6
  webtop clones = 7 concurrent KDE containers in 12 GiB / 61 GiB peak
  host RAM, full run 2m51s wall, peak system vmalloc 1.05 GiB. Per-clone
  resident set drops to ~580 MiB after CoW page sharing kicks in.
- **`--copies=N>1` on KDE webtop *still* hits the unix-socket netns
  issue even after `b205e4e`.** Workaround in the smoke: **serial
  `--copies=1` calls**. Our implementation will issue `n` serial calls
  and not depend on `--copies=N>1`.
- **Per-`/config` tmpfs is mandatory; per-`/run` and `/tmp` recommended.**
  Rootfs btrfs subvolume otherwise carries live unix sockets that CRIU
  can't unlink during restore.
- **Selkies HTTPS reachability after clone** is verified with:
  ```bash
  curl -k -m 5 -o /dev/null -w '%{http_code}' \
      -u admin:changeme "https://localhost:$port/"
  # expect 200
  ```

---

## Part 3 — Mapping GTA's choices onto `webtop-kde:osworld`

### 3.1 Side-by-side

| Property | GTA container | Our `webtop-kde:osworld` | Implication |
|---|---|---|---|
| Base image | `python:3.11-slim` | `ghcr.io/linuxserver/baseimage-selkies:ubuntunoble` (KDE) | We ARE the "minefield" GTA dodged. |
| PID 1 | `tini` | s6-overlay supervision tree | Many child supervisors and services; CRIU dump much heavier. |
| In-container HTTP server | None | `osworld-server` Flask app on `:5000` (`webtop-kde/.worktrees/osworld-docker/root/opt/osworld-server/main.py`) | Drives the network-mode question (see 3.2). |
| Other listening ports | None | `:3001` selkies, `:8006` VNC (socat → 3001), `:8080` VLC, `:9222` Chromium CDP | Each clone needs distinct host ports OR distinct IPs. |
| Volumes | none | `VOLUME /config` declared (`Dockerfile:226`); compose remaps to tmpfs | Existing compose already has `tmpfs: - /config:size=4g` — that's correct for cloning. |
| Network model | `--network=none` | `bridge` (compose maps host ports) | tfork v0 incompatible. Use tfork v2 (post `0776c67`) OR ckpt path. |
| Agent ↔ container channel | `podman exec` (no HTTP) | `PythonController` over `http://<ip>:5000/...` | Either keep HTTP (Shape A) or shim PythonController to `podman exec curl` (Shape B). |
| io_uring | not relevant | chromium / KDE may open io_uring fds | Need `kernel.io_uring_disabled=2` host-side. |
| Storage driver | btrfs (required for tfork) | currently overlay | Must switch host podman storage to btrfs to use tfork. |

### 3.2 The agent ↔ container channel — the load-bearing decision

GTA solved `podman exec` vs HTTP by **deleting the HTTP server**. We can't.
OSWorld's eval pipeline, `PythonController`, `SetupController`, the
accessibility-tree path, and the `VLCPlayer` evaluator all hit the in-VM
HTTP server. Restructuring those is out of scope for this integration.

**Shape A — keep HTTP, ride tfork v2 with networking.** Container runs
with `bridge` networking (or per-clone macvlan). Each clone gets its own
host port mapping for `:5000` (and friends). `clone_vm` returns the new
mappings. **Recommended**, because v2's `0776c67` ships networked clones,
the v2 webtop e2e smoke ALREADY runs with bridge net, and we don't have
to surgery `PythonController`.

**Shape B — keep HTTP, drive it via `podman exec curl`.** Each clone
keeps listening on `:5000` *inside* its own netns; the host shims
`PythonController` so its requests become `podman exec <name> curl -s
http://127.0.0.1:5000/...`. This lets us run with `--network=none` and
use tfork v0 if v2 networking isn't available on the host. **Fallback
only.**

Default to **Shape A**.

### 3.3 Issues that transfer directly from GTA

These apply unchanged:
1. Single-process / quiet source tree before clone (`_quiesce_source`).
2. No bind mounts for state we want to fork. `/config` already on tmpfs.
3. Host sysctls: `fs.nr_open=1048576`, `kernel.io_uring_disabled=2`.
4. Use `runc` (not crun unless you're on the v2 in-tree crun build).
5. Use the in-tree podman / criu / conmon binaries (see §10).
6. `--log-driver=k8s-file` for any container we'll clone.
7. `TFORK_INIT_ONLY=1` whenever the source has been driven by `podman exec`.

### 3.4 Issues unique to us

These are *not* covered by GTA's playbook and we have to solve:

1. **Per-clone port allocation.** `clone_vm(handle, n)` must produce N
   containers each with distinct host ports for `5000, 9222, 8006, 8080,
   3001`. See §6.5.
2. **Multi-stage ready signal.** `pgrep -f plasmashell` is necessary but
   not sufficient. We also need `osworld-server` accepting HTTP on the
   clone's mapped `:5000` port. See §6.4.
3. **Recursive cloning across rounds.** Until the mount-id gap closes,
   round R≥2 source is itself a clone, which tfork can't safely
   reclone. Mitigation in §6.7 (auto-fallback to ckpt for gen>0).
4. **OSWorld `SetupController` runs once on the source.** Confirmed
   semantics: `osworld_setup/s3/lib_run_single.py:79` calls
   `env.reset(task_config=example)` exactly once before any agent loop;
   `parallel_orchestrator.run` never calls reset. The runner script
   must run the equivalent setup BEFORE handing the source to
   `orchestrator.run(...)`. See §7.
5. **Per-clone disk usage.** `localhost/ubuntu-webtop:test` measurements
   showed ~3-4 GB image + tiny per-clone overhead at start (CoW). KDE
   diverges fast — running chromium scribbles megabytes per second.
   Plan ~20 GB scratch on the btrfs filesystem at `n_branches=4 ×
   depth=8`.

---

## Part 4 — The contract `s3_parallel` expects (reproduced inline)

Reading the orchestrator and contract code directly from this repo so the
implementer never has to open these files.

### 4.1 The `VMInterface` ABC — full source

`gui_agents/s3_parallel/agents/vm_interface.py` (30 lines, all abstract):

```python
import abc
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class VMHandle:
    vm_id: str


class VMInterface(abc.ABC):
    @abc.abstractmethod
    def spawn_vms(self, n: int) -> List[VMHandle]: ...

    @abc.abstractmethod
    def clone_vm(self, handle: VMHandle, n: int) -> List[VMHandle]: ...

    @abc.abstractmethod
    def make_branch_env(self, handle: VMHandle): ...

    @abc.abstractmethod
    def get_observation(self, handle: VMHandle) -> Dict: ...

    @abc.abstractmethod
    def step(
        self, handle: VMHandle, action_code: str
    ) -> Tuple[Dict, float, bool, Dict]: ...

    @abc.abstractmethod
    def shutdown_vms(self, handles: List[VMHandle]) -> None: ...
```

### 4.2 The orchestrator's exact call sequence

`gui_agents/s3_parallel/agents/parallel_orchestrator.py:180-306`. Reduced
to the call sequence the impl must satisfy:

```python
def run(self, instruction):
    master_agent = BranchAgent(...)
    winner_handle = self.vm_interface.spawn_vms(1)[0]              # round 0

    for _round in range(max_rounds):
        round_depth = min(self.depth, self.max_steps - steps_used)

        # Fan out: clone (n_branches - 1) extras from the winner.
        if self.n_branches > 1:
            new_handles = self.vm_interface.clone_vm(
                winner_handle, self.n_branches - 1
            )
        else:
            new_handles = []

        all_handles = [winner_handle] + new_handles
        branches    = [master_agent] + [master_agent.clone()
                                        for _ in range(self.n_branches - 1)]

        # Bind each (branch, handle): controller comes via make_branch_env.
        for branch_id in range(self.n_branches):
            bind_vm_to_agent(self.vm_interface,
                             branches[branch_id],
                             all_handles[branch_id],
                             branch_id=branch_id)

        # Run all branches in parallel for round_depth steps each.
        with ThreadPoolExecutor(max_workers=self.n_branches) as pool:
            futures = {pool.submit(self._run_branch_terminal_aware,
                                   branches[bid], all_handles[bid],
                                   instruction, bid, round_depth): bid
                       for bid in range(self.n_branches)}
            # Each worker calls:
            #   current_obs = self.vm_interface.get_observation(handle)
            #   for turn in range(round_depth):
            #       info, actions = branch.predict(instruction, current_obs)
            #       action_code   = self._extract_single_action(actions)
            #       current_obs, _r, _d, _i = self.vm_interface.step(handle, action_code)

        winner_idx     = self._select_winner_with_retry(...)
        master_agent   = branches[winner_idx]
        winner_handle  = all_handles[winner_idx]
        loser_handles  = [h for i, h in enumerate(all_handles) if i != winner_idx]
        if loser_handles:
            self.vm_interface.shutdown_vms(loser_handles)          # round end

    self.vm_interface.shutdown_vms([winner_handle])                # outer finally
```

`bind_vm_to_agent` (`parallel_orchestrator.py:15-20`):

```python
def bind_vm_to_agent(vm_interface, branch, handle, branch_id):
    branch_env = vm_interface.make_branch_env(handle)
    branch.grounding_agent.env = branch_env                # MUST have .controller
    branch.grounding_agent.obs = vm_interface.get_observation(handle)
    branch.grounding_agent.last_code_agent_result = None
    branch.branch_id = branch_id
```

Concurrency rules implied by this:
- `clone_vm` and `shutdown_vms` are main-thread only; never called
  concurrently with any branch's `step()` on the same handle.
- `get_observation` and `step` are called concurrently from
  `ThreadPoolExecutor` threads, **on different handles**. Same-handle
  concurrency is not required.
- `_run_branch_terminal_aware` is wrapped in
  `branch_round_timeout=300s` (`parallel_orchestrator.py:50`). Per-`step`
  must be bounded so a wedged container doesn't deadlock the timeout.

### 4.3 `Trajectory` shape (return value of `orchestrator.run`)

`gui_agents/s3_parallel/core/trajectory.py` (full file):

```python
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TrajectoryStep:
    turn_count: int
    screenshot: bytes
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

The orchestrator dereferences `current_obs["screenshot"]` directly
(`parallel_orchestrator.py:112,125,133,144`). **PNG bytes under the
`"screenshot"` key are mandatory; everything else is optional.**

### 4.4 Action language — what `step(action_code)` must accept

From `OSWorld/desktop_env/desktop_env.py:385-419` (the canonical
reference impl). `action_code` is a string, one of:

- **`"WAIT"`** — sleep `pause` seconds (default 2).
- **`"DONE"`** — terminal success.
- **`"FAIL"`** — terminal failure.
- **anything else** — pyautogui Python source, executed via
  `controller.execute_python_command(fixed_command)`.

Return shape: `(obs_dict, reward, done, info)`. The orchestrator only
uses `obs_dict["screenshot"]`. `reward`, `done`, `info` may be stub
values (`0.0, False, {}`) for our purposes — terminal handling is by the
orchestrator's `_parse_terminal_action` (`parallel_orchestrator.py:61-67`).

`DesktopEnv.step` reproduced (~30 lines distilled):

```python
def step(self, action, pause=2):
    reward, done, info = 0, False, {}
    if action == 'WAIT':
        time.sleep(pause)
    elif action == 'FAIL':
        done = True; info = {"fail": True}
    elif action == 'DONE':
        done = True; info = {"done": True}
    if action in ('WAIT', 'FAIL', 'DONE'):
        self.controller.execute_action(action)
    else:
        fixed_command = _fix_pyautogui_less_than_bug(action)
        self.controller.execute_python_command(fixed_command)
    obs = self._get_obs()             # {"screenshot": ..., "accessibility_tree": ...}
    return obs, reward, done, info
```

**Our `PodmanVMInterface.step` should mirror this shape exactly.**

---

## Part 5 — Container-side configuration we depend on

### 5.1 Existing `webtop-kde:osworld` image (the worktree)

**Location:** `/home/hansin/projects/CUA/webtop-kde/.worktrees/osworld-docker/`.
Per `feedback_canonical_dockerfile.md`, OSWorld container edits go to
**this worktree on `feat/osworld-docker`**, not main `ubuntu-kde`.

Key existing properties (from the worktree's `Dockerfile` and
`docker-compose.yml`):

- Base: `ghcr.io/linuxserver/baseimage-selkies:ubuntunoble`.
- Exposes ports: `3000 3001 5000 8006 8080 9222` (`Dockerfile:225`).
- `VOLUME /config` declared; compose mounts as `tmpfs: - /config:size=4g`.
- Entry: s6-overlay; `osworld-bootstrap` waits for plasmashell then
  launches `/opt/osworld-server/main.py`.
- pyautogui FAILSAFE patched off (`Dockerfile:201-206`).
- LibreOffice UNO `.pth` injected into `/lsiopy` (`Dockerfile:218-222`).

**`docker-compose.yml` (current, full):**

```yaml
services:
  webtop:
    image: webtop-kde:osworld
    container_name: webtop-osworld
    security_opt:
      - seccomp=unconfined
    environment:
      - PUID=1000
      - PGID=1000
      - TZ=Etc/UTC
      - CUSTOM_USER=admin
      - PASSWORD=changeme
      - QT_ACCESSIBILITY=1
      - NO_AT_BRIDGE=0
      - CHROMIUM_REMOTE_DEBUGGING_PORT=9222
    tmpfs:
      - /config:size=4g,uid=1000,gid=1000,mode=0755
    ports: [3001:3001, 5000:5000, 8006:8006, 8080:8080, 9222:9222]
    shm_size: 2gb
    restart: "no"
```

### 5.2 In-container `osworld-server` HTTP surface

`webtop-kde/.worktrees/osworld-docker/root/opt/osworld-server/main.py`
(Flask app on `:5000`). Endpoints `PythonController` actually hits:

| Endpoint | Method | Source line (main.py) | PythonController method |
|---|---|---|---|
| `/screenshot` | GET | 280 | `get_screenshot()` (returns PNG bytes) |
| `/execute` | POST | 93 | `execute_python_command(cmd)` |
| `/setup/execute` | POST | 93 | (alias of `/execute`) |
| `/accessibility` | GET | (search `'/accessibility'`) | `get_accessibility_tree()` |
| `/terminal` | GET | (search `'/terminal'`) | `get_terminal_output()` |
| `/file` | POST | 1172 (`/setup/upload`); also `/file` | `get_file(path)` |
| `/start_recording` | POST | 1511 | `start_recording()` |
| `/setup/launch` | POST | 256 | used by `SetupController` |
| `/setup/open_file`, `/setup/activate_window`, `/setup/close_window`, `/setup/change_wallpaper`, `/setup/download_file` | POST | 1245-1465 | used by `SetupController` |

**Ready check** for our `PodmanVMInterface`:

```python
GET http://127.0.0.1:<mapped_5000>/screenshot
expect 200 + valid PNG/JPEG magic bytes
```

This matches `PythonController._is_valid_image_response`
(`OSWorld/desktop_env/controllers/python.py:24-40`), so a `200` here means
the server is genuinely able to capture an X11 screenshot, not just that
Flask is up.

### 5.3 `osworld-bootstrap` (in-container) — sequencing for ready signal

`webtop-kde/.worktrees/osworld-docker/root/usr/local/bin/osworld-bootstrap`:

1. Forwards VNC: `socat TCP-LISTEN:8006,fork,reuseaddr TCP:127.0.0.1:3001`.
2. Polls (180s) for `xdpyinfo -display :1` AND
   (`pgrep -x plasmashell` OR `pgrep -x plasma_session`).
3. Once those are up, `cd /opt/osworld-server && exec python3 main.py`.

So the multi-stage ready signal we need is:

```
1. Container Running        (podman inspect ... .State.Running)
2. plasmashell up           (podman exec ... pgrep -x plasmashell)
3. osworld-server up        (podman exec ... pgrep -f /opt/osworld-server/main.py)
4. /screenshot returns 200  (curl on the mapped host port)
```

Stages 2-4 typically take 30-90 seconds on a fresh container. After a
**clone**, stages 1-3 are inherited (the daemon survived the fork);
stage 4 just verifies the mapped port is wired.

### 5.4 Required Dockerfile / compose edits for cloneability

**Minimum-diff changes** to make `webtop-kde:osworld` cloneable. All go
in the worktree (`webtop-kde/.worktrees/osworld-docker`).

1. **`docker-compose.yml`:** add `/tmp` and `/run` tmpfs entries (parity
   with the v2 webtop e2e smoke):
   ```yaml
   tmpfs:
     - /config:size=4g,uid=1000,gid=1000,mode=0755
     - /tmp:size=1g
     - /run:size=256m
   ```
2. **`docker-compose.yml`:** when cloning is in play, run with
   `log-driver: k8s-file`. Either edit compose or document this in the
   runner script's `podman run` invocation (we'll do the latter — see
   §6.3).
3. **No Dockerfile edits required for the green path.** If a Rung 2
   smoke (§8) discovers `osworld-server` itself opens an
   `anon_inode:[io_uring]` fd despite `kernel.io_uring_disabled=2`, we
   add a Python-level workaround at that point.

---

## Part 6 — `PodmanVMInterface` implementation skeleton

**File:** `gui_agents/s3_parallel/agents/podman_vm_interface.py` (new).

This is paste-and-tweak. Names match the abstract base; method
signatures are exactly what `parallel_orchestrator.py` calls.

### 6.1 Imports + records

```python
"""PodmanVMInterface — clones a webtop-kde:osworld container per branch.

Source-of-truth references:
  - Abstract base:    gui_agents/s3_parallel/agents/vm_interface.py
  - Orchestrator:     gui_agents/s3_parallel/agents/parallel_orchestrator.py
  - HTTP controller:  OSWorld/desktop_env/controllers/python.py
  - Dockerfile:       webtop-kde/.worktrees/osworld-docker/Dockerfile
  - Container ports:  5000 (osworld-server), 9222 (chromium CDP),
                      8006 (VNC via socat), 8080 (VLC), 3001 (selkies)
  - Clone scripts ref: os4agent/agents/gta/podman_clone_{tfork,ckpt}.sh
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import shlex
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

from desktop_env.controllers.python import PythonController  # OSWorld
from gui_agents.s3_parallel.agents.vm_interface import VMHandle, VMInterface

logger = logging.getLogger(__name__)


# Container-side ports — these are FIXED inside webtop-kde:osworld.
# The host-side port is allocated per-clone from a pool.
CONTAINER_PORTS = {
    "server":   5000,   # osworld-server (PythonController target)
    "chromium": 9222,
    "vnc":      8006,
    "vlc":      8080,
    "selkies":  3001,
}

# Total wait budgets.
SPAWN_READY_TIMEOUT_SEC   = 180   # plasmashell + osworld-server fresh boot
CLONE_READY_TIMEOUT_SEC   =  60   # daemons survive the fork; just port-mapping verify
SHUTDOWN_GRACE_SEC        =  10
QUIESCE_SLEEP_SEC         =   0.05


@dataclasses.dataclass
class _PodmanRecord:
    name: str                              # podman container name
    cid: str                               # podman container id
    host_ip: str                           # always "127.0.0.1" for localhost publish
    ports: Dict[str, int]                  # logical port name -> host port
    cloned_by: str                         # "spawn" | "tfork" | "ckpt"
    generation: int                        # 0 for source, +1 per clone
    controller: Optional[PythonController] # lazy
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
```

### 6.2 Class skeleton

```python
class PodmanVMInterface(VMInterface):
    def __init__(
        self,
        *,
        image: str = "webtop-kde:osworld",
        podman_bin: str = "podman",
        clone_method: str = "auto",          # "auto" | "tfork" | "ckpt"
        host_port_pool: range = range(15000, 16000),
        run_args_extra: Optional[List[str]] = None,
        env_extra: Optional[Dict[str, str]] = None,
        run_with_sudo: bool = True,           # rootful needed for CRIU
        leave_running_on_ckpt: bool = True,
        tcp_established_on_ckpt: bool = False,  # set True if your agent
                                                # holds open TCP from inside
                                                # the container
    ):
        self.image = image
        self.podman = shlex.split(podman_bin)
        if run_with_sudo and self.podman[0] != "sudo":
            self.podman = ["sudo"] + self.podman

        self._configured_clone_method = clone_method
        self._records: Dict[str, _PodmanRecord] = {}
        self._records_lock = threading.Lock()
        self._port_pool = list(host_port_pool)
        self._port_lock = threading.Lock()
        self._run_args_extra = list(run_args_extra or [])
        self._env_extra = dict(env_extra or {})
        self._leave_running_on_ckpt = leave_running_on_ckpt
        self._tcp_established_on_ckpt = tcp_established_on_ckpt

        # Decide once, log loudly.
        self._effective_clone_method = self._resolve_clone_method()
        logger.info("PodmanVMInterface clone_method=%s (configured=%s)",
                    self._effective_clone_method, clone_method)

    # ------------------------------------------------------------------
    # Public VMInterface impl
    # ------------------------------------------------------------------

    def spawn_vms(self, n: int) -> List[VMHandle]:
        return [self._spawn_one(idx=i) for i in range(n)]

    def clone_vm(self, source: VMHandle, n: int) -> List[VMHandle]:
        if n == 0:
            return []
        rec_src = self._records[source.vm_id]

        method = self._method_for_source(rec_src)   # may downgrade tfork->ckpt
        self._quiesce_source(rec_src)

        if method == "tfork":
            handles = self._clone_tfork_serial(rec_src, n)
        else:
            handles = self._clone_ckpt(rec_src, n)

        # Wait for each clone's :5000 to answer 200.
        self._wait_until_ready(handles, timeout=CLONE_READY_TIMEOUT_SEC,
                               require_plasmashell=False)
        return handles

    def make_branch_env(self, handle: VMHandle):
        rec = self._records[handle.vm_id]
        with rec.lock:
            if rec.controller is None:
                rec.controller = PythonController(
                    vm_ip=rec.host_ip,
                    server_port=rec.ports["server"],
                )
        return _PodmanBranchEnv(controller=rec.controller, record=rec)

    def get_observation(self, handle: VMHandle) -> Dict:
        rec = self._records[handle.vm_id]
        controller = self._ensure_controller(rec)
        screenshot = controller.get_screenshot()
        return {
            "screenshot": screenshot,
            "accessibility_tree": None,
            "terminal": None,
            "instruction": None,
        }

    def step(self, handle: VMHandle, action_code: str
            ) -> Tuple[Dict, float, bool, Dict]:
        # Mirror DesktopEnv.step shape exactly.
        rec = self._records[handle.vm_id]
        controller = self._ensure_controller(rec)
        reward, done, info = 0.0, False, {}

        normalized = action_code.strip().upper()
        if normalized == "WAIT":
            time.sleep(2)
        elif normalized == "FAIL":
            done = True
            info = {"fail": True}
        elif normalized == "DONE":
            done = True
            info = {"done": True}
        else:
            controller.execute_python_command(action_code)

        return self.get_observation(handle), reward, done, info

    def shutdown_vms(self, handles: List[VMHandle]) -> None:
        for h in handles:
            try:
                self._shutdown_one(h)
            except Exception:
                logger.warning("shutdown failed for %s", h.vm_id, exc_info=True)
```

### 6.3 `_spawn_one` — round-0 fresh container

```python
    def _spawn_one(self, idx: int) -> VMHandle:
        name  = f"agentS3-{int(time.time())}-{idx}"
        ports = self._allocate_ports()      # host-side, distinct for each
        publish_args = []
        for logical, host_port in ports.items():
            publish_args += ["-p", f"127.0.0.1:{host_port}:{CONTAINER_PORTS[logical]}"]

        cmd = self.podman + [
            "run", "-d",
            "--name", name,
            "--log-driver=k8s-file",            # in-tree conmon may lack journald
            "--security-opt", "seccomp=unconfined",
            "--shm-size=2g",
            "--tmpfs", "/config:size=4g,uid=1000,gid=1000,mode=0755",
            "--tmpfs", "/tmp:size=1g",
            "--tmpfs", "/run:size=256m",
            "-e", "PUID=1000",
            "-e", "PGID=1000",
            "-e", "TZ=Etc/UTC",
            "-e", "CUSTOM_USER=admin",
            "-e", "PASSWORD=changeme",
            "-e", "QT_ACCESSIBILITY=1",
            "-e", "NO_AT_BRIDGE=0",
            "-e", "CHROMIUM_REMOTE_DEBUGGING_PORT=9222",
            "--cap-add=CHECKPOINT_RESTORE",
            "--cap-add=AUDIT_WRITE",
            *publish_args,
            *self._run_args_extra,
            self.image,
        ]
        for k, v in self._env_extra.items():
            cmd[len(cmd)-1:len(cmd)-1] = ["-e", f"{k}={v}"]   # before image

        cid = self._run_capture(cmd).strip()
        rec = _PodmanRecord(
            name=name, cid=cid, host_ip="127.0.0.1",
            ports=ports, cloned_by="spawn", generation=0,
            controller=None,
        )
        with self._records_lock:
            self._records[name] = rec
        h = VMHandle(name)
        self._wait_until_ready([h], timeout=SPAWN_READY_TIMEOUT_SEC,
                               require_plasmashell=True)
        return h
```

### 6.4 Multi-stage ready check

```python
    def _wait_until_ready(self, handles, *, timeout, require_plasmashell):
        deadline = time.time() + timeout
        for h in handles:
            rec = self._records[h.vm_id]
            self._wait_running(rec, deadline)
            if require_plasmashell:
                self._wait_plasmashell(rec, deadline)
                self._wait_osworld_server(rec, deadline)
            self._wait_screenshot_200(rec, deadline)

    def _wait_running(self, rec, deadline):
        while time.time() < deadline:
            out = self._run_capture(self.podman + [
                "inspect", "-f", "{{.State.Running}}", rec.name])
            if out.strip() == "true":
                return
            time.sleep(0.5)
        raise TimeoutError(f"{rec.name}: container never reached State.Running")

    def _wait_plasmashell(self, rec, deadline):
        while time.time() < deadline:
            try:
                self._run_capture(self.podman + [
                    "exec", rec.name, "bash", "-lc",
                    "pgrep -x plasmashell || pgrep -x plasma_session"])
                return
            except subprocess.CalledProcessError:
                time.sleep(1)
        raise TimeoutError(f"{rec.name}: plasmashell never came up")

    def _wait_osworld_server(self, rec, deadline):
        while time.time() < deadline:
            try:
                self._run_capture(self.podman + [
                    "exec", rec.name, "bash", "-lc",
                    "pgrep -f /opt/osworld-server/main.py"])
                return
            except subprocess.CalledProcessError:
                time.sleep(1)
        raise TimeoutError(f"{rec.name}: osworld-server never started")

    def _wait_screenshot_200(self, rec, deadline):
        # Use a fresh PythonController; cheaper than constructing one
        # via make_branch_env at this stage.
        ctrl = PythonController(vm_ip=rec.host_ip,
                                server_port=rec.ports["server"])
        while time.time() < deadline:
            png = ctrl.get_screenshot()
            if png and png[:8] == b"\x89PNG\r\n\x1a\n":
                return
            time.sleep(1)
        raise TimeoutError(f"{rec.name}: /screenshot never returned a valid PNG")
```

### 6.5 Port pool

```python
    def _allocate_ports(self) -> Dict[str, int]:
        with self._port_lock:
            picks = {}
            for logical in CONTAINER_PORTS:
                while True:
                    if not self._port_pool:
                        raise RuntimeError("port pool exhausted")
                    candidate = self._port_pool.pop(0)
                    if _port_is_free(candidate):
                        picks[logical] = candidate
                        break
        return picks

    def _free_ports(self, ports: Dict[str, int]):
        with self._port_lock:
            for p in ports.values():
                self._port_pool.append(p)


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False
```

### 6.6 `_quiesce_source`

```python
    def _quiesce_source(self, rec: _PodmanRecord) -> None:
        """Mirror os4agent/agents/gta/bench.py:_quiesce_source.

        Force tini in the source to finish reaping any stale podman-exec
        children (e.g. our own _wait_plasmashell probes) before CRIU
        snapshots the task tree. Without this, tfork's restorer sees a
        vpid for an already-exited bash and the cloned copies fail to
        signal ready.
        """
        try:
            self._run_capture(self.podman + ["exec", rec.name, "true"],
                              timeout=5)
        except Exception:
            pass
        time.sleep(QUIESCE_SLEEP_SEC)
```

### 6.7 Clone-method selection (recursive-clone fallback)

```python
    def _resolve_clone_method(self) -> str:
        configured = self._configured_clone_method
        if configured in ("tfork", "ckpt"):
            return configured
        # auto: probe and choose.
        if not os.path.exists("/dev/vma_cherrypick"):
            logger.info("/dev/vma_cherrypick missing → ckpt")
            return "ckpt"
        try:
            tfork_supported = self._run_capture(self.podman + [
                "info", "-f", "{{.Host.Criu.Tfork.Supported}}"]).strip()
            storage_driver  = self._run_capture(self.podman + [
                "info", "-f", "{{.Store.GraphDriverName}}"]).strip()
        except Exception:
            return "ckpt"
        if tfork_supported == "true" and storage_driver == "btrfs":
            return "tfork"
        return "ckpt"

    def _method_for_source(self, rec: _PodmanRecord) -> str:
        # Recursive-clone gap (tfork v2): cloning a tfork-created container
        # again hits "Can't lookup mount=130 ..." because executable
        # mappings retain host-relative paths in /proc/<pid>/maps. Until
        # the gap is closed in criu_integration_v2, downgrade to ckpt for
        # gen>0.
        if self._effective_clone_method == "tfork" and rec.generation > 0:
            logger.warning("tfork→ckpt fallback for gen=%d source %s "
                           "(recursive-clone gap)", rec.generation, rec.name)
            return "ckpt"
        return self._effective_clone_method
```

### 6.8 `_clone_tfork_serial`

```python
    def _clone_tfork_serial(self, rec_src: _PodmanRecord, n: int
                            ) -> List[VMHandle]:
        """Issue n serial `--copies=1` calls.

        Why serial: --copies=N>1 on the KDE webtop hits a unix-socket
        netns collapse (EADDRINUSE) per
        os4agent:docs/ubuntu-webtop-e2e-test-plan.md §status-2026-05-04.
        Workaround in their smoke is exactly this: serial --copies=1.
        Per-clone wall is sub-second on the v2 toolchain, so serial is
        cheap.

        Pre-conditions (preflight already validated by _resolve_clone_method):
            - btrfs storage, tfork supported, /dev/vma_cherrypick exists.

        Env vars set for the clone script's behavior:
            SKIP_PREFLIGHT=1   skip per-call podman info/inspect
            TFORK_INIT_ONLY=1  drop non-init tasks (essential when source
                               has been driven by `podman exec`)
        """
        new_handles = []
        for i in range(n):
            br_name = f"{rec_src.name}-br{int(time.time()*1000)}-{i}"
            ports   = self._allocate_ports()

            # podman container clone --live --copies=1 forks; we then
            # rebind ports via inspect+publish? NOT supported on clone.
            # Trick: --publish on `clone --live` IS supported on the v2
            # toolchain (see docs/CRIU_TFORK_INTEGRATION_DESIGN.md §podman).
            # If unavailable, fall back to ckpt for that clone.
            cmd = self.podman + [
                "container", "clone", "--live",
                "--name", br_name,
                *self._publish_args(ports),
                rec_src.name,
            ]
            env = {**os.environ,
                   "SKIP_PREFLIGHT": "1",
                   "TFORK_INIT_ONLY": "1"}
            try:
                self._run_capture(cmd, env=env, timeout=30)
            except subprocess.CalledProcessError:
                # On any tfork failure, downgrade THIS clone to ckpt
                # so the round can proceed.
                logger.warning("tfork clone failed for branch %d; "
                               "falling back to ckpt", i)
                self._free_ports(ports)
                new_handles.append(self._clone_ckpt_one(rec_src, i))
                continue

            cid = self._run_capture(self.podman + [
                "inspect", "-f", "{{.Id}}", br_name]).strip()
            rec = _PodmanRecord(
                name=br_name, cid=cid, host_ip="127.0.0.1",
                ports=ports, cloned_by="tfork",
                generation=rec_src.generation + 1, controller=None,
            )
            with self._records_lock:
                self._records[br_name] = rec
            new_handles.append(VMHandle(br_name))
        return new_handles

    def _publish_args(self, ports: Dict[str, int]) -> List[str]:
        out = []
        for logical, host_port in ports.items():
            out += ["-p", f"127.0.0.1:{host_port}:{CONTAINER_PORTS[logical]}"]
        return out
```

### 6.9 `_clone_ckpt`

```python
    def _clone_ckpt(self, rec_src: _PodmanRecord, n: int) -> List[VMHandle]:
        """Universal fallback: checkpoint --export → restore --import × N."""
        import tempfile
        ckpt_dir = tempfile.mkdtemp(prefix="agentS3-ckpt-")
        ckpt = os.path.join(ckpt_dir, "ckpt.tar.gz")

        # Mirror os4agent/agents/gta/podman_clone_ckpt.sh:42-49
        ckpt_cmd = self.podman + ["container", "checkpoint", "--export", ckpt]
        if self._leave_running_on_ckpt:
            ckpt_cmd.insert(-2, "--leave-running")
        if self._tcp_established_on_ckpt:
            ckpt_cmd.insert(-2, "--tcp-established")
        ckpt_cmd.insert(-2, "--file-locks")
        ckpt_cmd.append(rec_src.name)
        self._run_capture(ckpt_cmd, timeout=300)

        new_handles = []
        for i in range(n):
            new_handles.append(self._clone_ckpt_restore_one(rec_src, ckpt, i))
        # Caller may want to keep the tarball for retry — leave for now;
        # cleaned on shutdown of this PodmanVMInterface instance.
        return new_handles

    def _clone_ckpt_restore_one(self, rec_src, ckpt, idx):
        br_name = f"{rec_src.name}-br{int(time.time()*1000)}-{idx}"
        ports = self._allocate_ports()
        cmd = self.podman + [
            "container", "restore",
            "--import", ckpt,
            "--name",   br_name,
            "--file-locks",
            *self._publish_args(ports),
        ]
        self._run_capture(cmd, timeout=300)
        cid = self._run_capture(self.podman + [
            "inspect", "-f", "{{.Id}}", br_name]).strip()
        rec = _PodmanRecord(
            name=br_name, cid=cid, host_ip="127.0.0.1",
            ports=ports, cloned_by="ckpt",
            generation=rec_src.generation + 1, controller=None,
        )
        with self._records_lock:
            self._records[br_name] = rec
        return VMHandle(br_name)

    def _clone_ckpt_one(self, rec_src, idx):
        # Convenience used by tfork→ckpt fallback. Single-clone ckpt
        # without re-exporting if a prior export from the same source
        # is still on disk in this clone_vm call. For simplicity here,
        # just call _clone_ckpt with n=1.
        return self._clone_ckpt(rec_src, 1)[0]
```

### 6.10 Shutdown

```python
    def _shutdown_one(self, handle: VMHandle):
        with self._records_lock:
            rec = self._records.pop(handle.vm_id, None)
        if rec is None:
            return                                   # idempotent
        try:
            subprocess.run(self.podman + ["rm", "-f", "-t", "5", rec.name],
                           timeout=SHUTDOWN_GRACE_SEC + 5,
                           check=False, capture_output=True)
        finally:
            self._free_ports(rec.ports)

    def _ensure_controller(self, rec) -> PythonController:
        with rec.lock:
            if rec.controller is None:
                rec.controller = PythonController(
                    vm_ip=rec.host_ip, server_port=rec.ports["server"])
            return rec.controller

    def _run_capture(self, cmd, *, env=None, timeout=60) -> str:
        proc = subprocess.run(cmd, env=env, timeout=timeout,
                              capture_output=True, text=True, check=True)
        return proc.stdout
```

### 6.11 The branch-env adapter

```python
class _PodmanBranchEnv:
    """Lightweight env-shaped object for grounding code.

    parallel_orchestrator.bind_vm_to_agent assigns this to
    branch.grounding_agent.env. It must expose `.controller`. Anything
    else gui_agents/s3 grounding uses (env.controller.<x>) goes through
    PythonController, which is the OSWorld implementation reused
    verbatim — so as long as `.controller` is a PythonController
    instance, no s3-side changes are needed.
    """
    def __init__(self, controller: PythonController, record: _PodmanRecord):
        self.controller = controller
        self._record = record   # for debugging only; not part of the contract
```

### 6.12 Behavior summary an implementer can paste into a docstring

- `spawn_vms(1)` boots one fresh container, waits up to 180s for the
  `plasmashell → osworld-server → /screenshot 200` triple. Returns one
  `VMHandle`.
- `clone_vm(h, n)` quiesces, clones n times via tfork (serial
  `--copies=1`) or ckpt (single export, n parallel restores). On each
  clone failure, falls back to ckpt for that one clone. Waits up to 60s
  per clone for `/screenshot 200` (plasmashell + osworld-server are
  inherited live, so usually instant). Recursive (gen>0) source forces
  ckpt.
- `make_branch_env(h)` returns `_PodmanBranchEnv(controller=...)` with
  a lazily-constructed `PythonController(vm_ip="127.0.0.1",
  server_port=<mapped 5000>)`.
- `step(h, action)` mirrors `DesktopEnv.step` exactly. Returns
  `(obs_dict, 0.0, done, info)`. `obs_dict["screenshot"]` is PNG bytes.
- `shutdown_vms([...])` runs `podman rm -f -t 5` for each, frees host
  ports, idempotent.

---

## Part 7 — Runner script `run_parallel_podman.py`

**File:** `osworld_setup/s3/run_parallel_podman.py` (new). Mirrors the
arg shape of `run_local.py:880-958` but skips `DesktopEnv` entirely and
plumbs `PodmanVMInterface` through `ParallelOrchestrator`.

### 7.1 Engine params reproduction

`run_local.py:910-924`:

```python
engine_params = {
    "engine_type": args.model_provider,
    "model": args.model,
    "base_url": getattr(args, "model_url", ""),
    "api_key": getattr(args, "model_api_key", ""),
    "temperature": getattr(args, "model_temperature", None),
}
engine_params_for_grounding = {
    "engine_type": args.ground_provider,
    "model": args.ground_model,
    "base_url": getattr(args, "ground_url", ""),
    "api_key": getattr(args, "ground_api_key", ""),
    "grounding_width": args.grounding_width,
    "grounding_height": args.grounding_height,
}
```

For our runner we need a third dict, `worker_engine_params`, which
`ParallelOrchestrator.__init__` requires. In single-rollout
`run_local.py` this concept doesn't appear because `AgentS3` is built
once. We can default it to `engine_params` (the master uses generation
params for both planning and worker decisions).

```python
worker_engine_params = dict(engine_params)        # same as planner
tot_engine_params    = dict(engine_params)        # selector LLM
```

### 7.2 Grounding factory

`branch_agent.py:19-20` calls
`grounding_agent_factory(**grounding_agent_factory_kwargs)`. So we hand
in a callable that returns a fresh `OSWorldACI` per branch:

```python
from gui_agents.s3.agents.grounding import OSWorldACI

def grounding_factory(env, platform, engine_params_for_generation,
                      engine_params_for_grounding, width, height):
    return OSWorldACI(
        env=env,
        platform=platform,
        engine_params_for_generation=engine_params_for_generation,
        engine_params_for_grounding=engine_params_for_grounding,
        width=width,
        height=height,
    )

grounding_factory_kwargs = {
    "env": None,           # bind_vm_to_agent overwrites this per branch
    "platform": "linux",
    "engine_params_for_generation": engine_params,
    "engine_params_for_grounding": engine_params_for_grounding,
    "width": args.screen_width,
    "height": args.screen_height,
}
```

`bind_vm_to_agent` (`parallel_orchestrator.py:15-20`) overwrites
`grounding_agent.env` after construction, so the `env=None` default is
harmless.

### 7.3 Top-level main

```python
def main():
    args = parse_args()
    engine_params, engine_params_for_grounding, \
        worker_engine_params, tot_engine_params = build_engine_params(args)

    grounding_factory_kwargs = {
        "env": None,
        "platform": "linux",
        "engine_params_for_generation": engine_params,
        "engine_params_for_grounding": engine_params_for_grounding,
        "width": args.screen_width,
        "height": args.screen_height,
    }

    vm = PodmanVMInterface(
        image=args.image,
        clone_method=args.clone_method,
        run_with_sudo=args.sudo,
        tcp_established_on_ckpt=args.ckpt_tcp_established,
    )

    orch = ParallelOrchestrator(
        n_branches=args.n_branches,
        depth=args.round_depth,
        max_steps=args.max_steps,
        tot_engine_params=tot_engine_params,
        worker_engine_params=worker_engine_params,
        grounding_agent_factory=grounding_factory,
        grounding_agent_factory_kwargs=grounding_factory_kwargs,
        platform="linux",
        max_trajectory_length=args.max_trajectory_length,
        enable_reflection=True,
        vm_interface=vm,
        branch_round_timeout=args.branch_round_timeout,
    )

    tasks = json.load(open(args.tasks_json))
    for task in tasks:
        out_dir = os.path.join(args.result_dir, task["id"])
        os.makedirs(out_dir, exist_ok=True)

        # Spawn the source, run OSWorld setup once, then hand to orch.
        [src] = vm.spawn_vms(1)
        try:
            run_setup_on_source(vm, src, task)
            traj = orch.run(task["instruction"])
            persist_trajectory(traj, out_dir)
        finally:
            # ParallelOrchestrator.run already calls shutdown_vms in its
            # outer finally, but only on the (possibly different) winner
            # handle. Our `src` is included if it was the round-0 winner.
            # Idempotence in shutdown_vms makes this safe to call again.
            vm.shutdown_vms([src])
```

### 7.4 OSWorld setup-on-source

The existing single-rollout loop in `lib_run_single.py:78-83` does:

```python
env.reset(task_config=example)
time.sleep(60)                     # let post-setup KDE settle
obs = env._get_obs()
```

The 60s sleep is unsafe for clone source quality (it's wall-clock
padding, not a real signal). For our runner we replace it with the
multi-stage ready check that's already inside `_spawn_one`. The
`SetupController` portion of `env.reset` we have to replicate
explicitly because we do not own a `DesktopEnv`:

```python
from desktop_env.controllers.setup import SetupController

def run_setup_on_source(vm, handle, task_config):
    rec = vm._records[handle.vm_id]              # internal access OK here
    controller = vm._ensure_controller(rec)
    setup = SetupController(
        vm_ip=rec.host_ip,
        server_port=rec.ports["server"],
        chromium_port=rec.ports["chromium"],
        vlc_port=rec.ports["vlc"],
        cache_dir="/tmp/agentS3-cache",
    )
    if "config" in task_config:
        for step in task_config["config"]:
            setup.setup(step)
    # No env.reset(); the spawn already left us in a clean state plus
    # the SetupController side-effects (apt-installed fixtures, browser
    # bookmarks, proxy, etc.).
```

### 7.5 Persisting trajectories

```python
def persist_trajectory(traj, out_dir):
    if traj.initial_screenshot:
        with open(os.path.join(out_dir, "step_0.png"), "wb") as f:
            f.write(traj.initial_screenshot)
    for step in traj.steps:
        with open(os.path.join(out_dir, f"step_{step.turn_count+1:03d}.png"),
                  "wb") as f:
            f.write(step.screenshot)
        with open(os.path.join(out_dir, "trace.jsonl"), "a") as f:
            f.write(json.dumps({
                "turn": step.turn_count,
                "action": step.action_code,
                "plan": step.plan,
                "reflection": step.reflection,
            }) + "\n")
    if traj.final_screenshot:
        with open(os.path.join(out_dir, "final.png"), "wb") as f:
            f.write(traj.final_screenshot)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump({"branch_id": traj.branch_id,
                   "is_done": traj.is_done,
                   "is_failed": traj.is_failed}, f)
```

### 7.6 Argparse defaults

```
--image webtop-kde:osworld
--clone-method auto             # auto | tfork | ckpt
--n-branches 2                  # raise to 4 once Rung 6 passes
--round-depth 2
--max-steps 8
--max-trajectory-length 8
--branch-round-timeout 300
--screen-width 1280 --screen-height 720
--model gpt-5.4-mini --model-provider openai
--ground-model claude-... --ground-provider anthropic
--tasks-json osworld_setup/s3/test_diverse10_no_thunderbird.json
--result-dir results/podman/<timestamp>/
--sudo                          # rootful podman; needed for CRIU
```

---

## Part 8 — Verification ladder

Each rung must pass before the next. All commands assume cwd is
`/home/hansin/projects/CUA/Agent-S` unless noted.

### Rung 0 — Host readiness

```bash
ls /dev/vma_cherrypick                                    # must exist
sudo podman info -f '{{.Host.Criu.Tfork.Supported}}'      # expect: true
sudo podman info -f '{{.Store.GraphDriverName}}'          # expect: btrfs
sysctl kernel.io_uring_disabled                           # expect: 2
sysctl fs.nr_open                                         # expect: 1048576
sudo podman --version
sudo crun --version          # only if RUNTIME=crun preferred (default runc)
sudo runc  --version
```

If any of these fails, see §10 for the toolchain build / install steps.

### Rung 1 — Image clone-only smoke (no agent, no OSWorld controller)

Reproduce the v2 webtop e2e shape on **our** image. This confirms our
container is cloneable on the v2 toolchain.

```bash
# Build the OSWorld webtop image once.
cd /home/hansin/projects/CUA/webtop-kde/.worktrees/osworld-docker
sudo podman build -t webtop-kde:osworld .

# Source.
sudo podman run -d --name webtop-src \
    --log-driver=k8s-file \
    --security-opt seccomp=unconfined \
    --shm-size=2g \
    --tmpfs /config:size=4g,uid=1000,gid=1000,mode=0755 \
    --tmpfs /tmp:size=1g \
    --tmpfs /run:size=256m \
    -e PUID=1000 -e PGID=1000 -e TZ=Etc/UTC \
    -e CUSTOM_USER=admin -e PASSWORD=changeme \
    -p 127.0.0.1:15001:5000 \
    -p 127.0.0.1:15002:9222 \
    -p 127.0.0.1:15003:8006 \
    -p 127.0.0.1:15004:8080 \
    -p 127.0.0.1:15005:3001 \
    webtop-kde:osworld

# Wait for plasmashell + osworld-server.
for i in $(seq 1 120); do
    sudo podman exec webtop-src bash -lc \
        'pgrep -x plasmashell && pgrep -f /opt/osworld-server/main.py' \
        >/dev/null 2>&1 && break
    sleep 1
done
curl -fsS -o /tmp/src-shot.png http://127.0.0.1:15001/screenshot
file /tmp/src-shot.png    # expect: PNG image data

# Clone via tfork v2 (single).
sudo podman exec webtop-src true              # quiesce
SKIP_PREFLIGHT=1 TFORK_INIT_ONLY=1 sudo podman container clone --live \
    --name webtop-br1 \
    -p 127.0.0.1:15011:5000 \
    -p 127.0.0.1:15012:9222 \
    webtop-src

# Verify clone responds.
curl -fsS -o /tmp/br1-shot.png http://127.0.0.1:15011/screenshot
file /tmp/br1-shot.png    # expect: PNG image data
```

If both screenshots are valid PNGs, **Rung 1 passes**. If clone fails:
- `Address already assigned` Phase B → tfork v2 networking missing on
  this host; rebuild podman/criu from `criu_integration_v2`.
- `copies failed to signal ready` → quiesce step missed; ensure
  `TFORK_INIT_ONLY=1` is set.

### Rung 2 — OSWorld liveness on a cloned container

```bash
# Inside the clone, verify execute_python_command works.
python3 -c '
from desktop_env.controllers.python import PythonController
c = PythonController(vm_ip="127.0.0.1", server_port=15011)
print("screenshot OK" if c.get_screenshot() else "FAIL")
c.execute_python_command("import pyautogui; pyautogui.moveTo(100, 100)")
'
```

If `screenshot OK` and the `execute_python_command` returns without
raising, **Rung 2 passes**. Failure here is the riskiest assumption in
Part 5 — `osworld-server` survival across CRIU dump+restore.

### Rung 3 — `PodmanVMInterface` unit smoke

`tests/s3_parallel/test_podman_vm_interface_smoke.py` (new, gated behind
an env flag because it requires a real container):

```python
import os, pytest
pytestmark = pytest.mark.skipif(
    os.environ.get("AGENTS3_PODMAN_SMOKE") != "1",
    reason="set AGENTS3_PODMAN_SMOKE=1 to run real-podman smoke",
)

from gui_agents.s3_parallel.agents.podman_vm_interface import PodmanVMInterface

def test_spawn_clone_step_shutdown():
    vm = PodmanVMInterface(image="webtop-kde:osworld", clone_method="auto")
    [src] = vm.spawn_vms(1)
    [br]  = vm.clone_vm(src, 1)
    obs = vm.get_observation(br)
    assert obs["screenshot"] and obs["screenshot"][:8] == b"\x89PNG\r\n\x1a\n"
    obs2, r, d, info = vm.step(br, "WAIT")
    assert obs2["screenshot"]
    assert (r, d, info) == (0.0, False, {})
    vm.shutdown_vms([src, br])
```

Run: `AGENTS3_PODMAN_SMOKE=1 pytest tests/s3_parallel/test_podman_vm_interface_smoke.py -v`.

### Rung 4 — Single-task end-to-end with branching

```bash
python -m osworld_setup.s3.run_parallel_podman \
    --tasks-json osworld_setup/s3/test_one_no_browser.json \
    --n-branches 2 --round-depth 1 --max-steps 4 \
    --result-dir /tmp/agentS3-rung4
```

Expect: a populated `/tmp/agentS3-rung4/<task_id>/` with at least
`step_0.png`, `final.png`, `result.json`, `trace.jsonl`. Container
log driver should not have errored.

### Rung 5 — Winner persists across rounds

```bash
python -m osworld_setup.s3.run_parallel_podman \
    --tasks-json osworld_setup/s3/test_one_no_browser.json \
    --n-branches 2 --round-depth 2 --max-steps 6 \
    --result-dir /tmp/agentS3-rung5
```

Inspect logs for the line:
```
WARNING tfork→ckpt fallback for gen=1 source <name> (recursive-clone gap)
```
This proves the fallback fires when round 1's winner becomes round 2's
source. Memory + ports cleanly reclaimed (`sudo podman ps -a` empty,
host port pool back to full size).

### Rung 6 — Diverse10 sweep at scale

```bash
python -m osworld_setup.s3.run_parallel_podman \
    --tasks-json osworld_setup/s3/test_diverse10_no_thunderbird.json \
    --n-branches 4 --round-depth 4 --max-steps 16 \
    --result-dir /tmp/agentS3-rung6
```

Watch in another shell: `watch -n 2 'sudo podman ps; echo;
sudo btrfs subvolume list /mnt/btrfs/podman/storage | wc -l; free -g'`.
The v2 measurements predict ~12 GiB peak RAM and ~20 GB btrfs scratch.

---

## Part 9 — Open questions to resolve before coding

These are the *blocking* uncertainties; everything in Parts 6-8 assumes
they resolve favorably. The implementer must answer them with
experiments, not assumptions.

1. **Does `osworld-server` (Flask) survive
   `podman container checkpoint --leave-running --file-locks --export`
   + `restore`?**
   **Reframed and partially answered 2026-05-05.** The load-bearing
   question is not whether `osworld-server` itself survives — we never
   reached that test. The actual blocker is that `podman container
   checkpoint` on the OSWorld webtop **fails at the dump stage** on
   vanilla runc/podman. Empirical:
   ```
   Error (criu/files-reg.c:1122): Can't create link remap for /config/.XDG/#415.
                                  Use link-remap option.
   Error (criu/cr-dump.c:1698): Dump files (pid: 425235) failed with -1
   Error (criu/cr-dump.c:2128): Dumping FAILED.
   ```
   Root cause: KDE's session manager `ksmserver` (and several
   `kded5`/`kwin_x11`/`kaccess`/`plasmashell` instances) atomically
   `mkstemp`+`unlink` files in `$XDG_RUNTIME_DIR=/config/.XDG`, then
   keep the fd open for the lifetime of the process. CRIU sees the
   open-but-deleted regular file (`/config/.XDG/#NNN (deleted)`) and
   refuses to dump it without `--link-remap`. Killing `ksmserver`
   doesn't help — plasma-session respawns it within ~2s and the new
   instance immediately re-acquires the same `mkstemp+unlink` pattern.
   **`/etc/criu/default.conf` with `link-remap` is ignored by runc**:
   runc constructs CRIU's RPC programmatically and does not read CRIU's
   default config. **`podman --runtime-flag link-remap`** does not
   work either: that injects the flag at runc's *global* position
   (before the subcommand), where runc rejects it (`flag provided but
   not defined: -link-remap`). `runc checkpoint --link-remap` (the
   subcommand flag) is reachable only by calling runc directly.

   **Mitigations in priority order:**
   (a) **Adopt os4agent `criu_integration_v2` podman/runc** — that
       branch's webtop-e2e success implies it patches link_remap
       propagation. This is the real fix and aligns with Path A from
       host-prep triage.
   (b) **Cherry-pick a 5-line patch into our `podman_many_copy`
       podman** to set `LinkRemap=true` in the go-criu `CriuOpts` —
       the field already exists at
       `vendor/github.com/checkpoint-restore/go-criu/v7/rpc/rpc.pb.go:727`,
       just unset by default. Cheapest fix if we want to stay on
       `podman_many_copy`.
   (c) **Strip ksmserver from the webtop image** — defeats the
       purpose of running KDE; not viable.
   (d) **Patch runc to default-on `--link-remap`** — done by
       distribution maintainers in some downstreams; we'd have to fork.

   Path B's degraded experiment cannot answer "does osworld-server
   survive restore" until (a) or (b) is in place. Q1's restore-side
   answer remains *blocked on toolchain*.

2. **Does `osworld-server` itself open io_uring fds despite
   `kernel.io_uring_disabled=2`?** **Resolved 2026-05-05 — NO.**
   Empirically probed inside the running source container with
   `kernel.io_uring_disabled=2` set on the host:
   ```
   $ sudo podman exec -u abc webtop-src ls -la /proc/$(pgrep -f main.py)/fd/
   /proc/437/fd/0  -> /dev/null
   /proc/437/fd/1  -> /tmp/osworld-server.log
   /proc/437/fd/2  -> /tmp/osworld-server.log
   /proc/437/fd/3  -> pipe:[86140814]
   /proc/437/fd/4  -> pipe:[86134635]
   /proc/437/fd/5  -> socket:[86139620]    # Flask listener
   /proc/437/fd/6  -> pipe:[86140815]
   /proc/437/fd/7  -> pipe:[86134636]
   /proc/437/fd/8  -> socket:[86144307]
   /proc/437/fd/9  -> anon_inode:[eventfd]
   /proc/437/fd/10 -> /dev/shm/pym-437-xafaa28u (deleted)
   /proc/437/fd/11 -> /dev/shm/pym-437-xafaa28u (deleted)
   /proc/437/fd/12 -> socket:[86145435]
   ```
   Total 13 fds, zero `io_uring` entries. Werkzeug uses Python's
   default `selectors` (epoll on Linux) — not io_uring. No launcher
   patch needed. The `(deleted)` /dev/shm entries are Python
   multiprocessing semaphore memory; CRIU handles those transparently
   as memfd, not as the regular-file blocker we hit in §9.1.
3. **Is `--copies=N>1` working on KDE webtop on the current
   `criu_integration_v2` head?** **Blocked on v2 toolchain.** Cannot
   be tested on Path B (vanilla podman 5.8.2 + criu 4.2 + overlay
   storage); requires `vma_cherrypick` kmod + btrfs storage + the
   v2 podman patches. Defer until Path A toolchain is built. The
   unix-socket netns workaround (serial `--copies=1`) is the safe
   default if we can't measure.
4. **Will the recursive-clone gap close before we ship?** Watch
   `os4agent/origin/criu_integration_v2` for a fix to
   `tfork_v2_recursive_clone_gap.md`. If it lands during integration,
   delete the `_method_for_source` downgrade in §6.7.
5. **Does the existing `SetupController` API match Rung 5's setup
   step exactly?** **Resolved 2026-05-05.** Read `OSWorld/desktop_env/controllers/setup.py:40-52`:
   ```python
   class SetupController:
       def __init__(self, vm_ip, server_port=5000, chromium_port=9222,
                    vlc_port=8080, cache_dir="cache", client_password="",
                    screen_width=1920, screen_height=1080):
   ```
   Takes ip+port directly, no `env` object dependency. `setup(config, use_proxy=False)`
   takes the task config's `config` list and dispatches to `_<type>_setup` methods
   over HTTP to `:server_port`. We instantiate one per clone with dynamically
   allocated ports. No facade needed.

Answering these moves the integration from "plausible" to "scheduled."

---

## Part 10 — Repos, branches, SHA pins, host prerequisites

### 10.1 Repos involved

| Repo | Path | Branch | Role |
|---|---|---|---|
| Agent-S (this) | `/home/hansin/projects/CUA/Agent-S` | `os4agents` | New `PodmanVMInterface` + runner. |
| webtop-kde | `/home/hansin/projects/CUA/webtop-kde/.worktrees/osworld-docker` | `feat/osworld-docker` | OSWorld-flavored webtop. ~3-line compose edit. |
| OSWorld | `/home/hansin/projects/CUA/OSWorld` | (whatever `Agent-S` pins) | `desktop_env.controllers.python.PythonController` reused verbatim. |
| os4agent | `/home/hansin/projects/CUA/os4agent` | `criu_integration_v2` | Source of podman/crun/criu/conmon binaries to install on the host. |
| podman | `/home/hansin/projects/CUA/podman` | (matches v2 SHAs in os4agent) | Build artifact. |
| criu | (submodule of os4agent) | `fe949158d` per `ubuntu-webtop-e2e-test-plan.md` | Build artifact. |

### 10.2 Build the v2 toolchain (one-time host setup)

From `os4agent/origin/criu_integration_v2:docs/ubuntu-webtop-e2e-test-plan.md`:

- criu submodule HEAD `fe949158d`, built in-tree.
- crun built against the in-tree libcriu (per `crun_build_setup.md`).
- podman submodule `e858f9550` built.
- conmon `2.2.1 dirty (c8cc2c4db)`.
- `/usr/local/sbin/criu` symlink → `/home/<user>/os4agent/criu/criu/criu`.

### 10.3 Host sysctls (set once)

```bash
sudo sysctl -w kernel.io_uring_disabled=2
sudo sysctl -w fs.nr_open=1048576
# Persist:
echo 'kernel.io_uring_disabled=2' | sudo tee /etc/sysctl.d/90-criu.conf
echo 'fs.nr_open=1048576'        | sudo tee -a /etc/sysctl.d/90-criu.conf
```

### 10.4 Host storage driver

```
# /etc/containers/storage.conf
[storage]
driver = "btrfs"
graphroot = "/mnt/btrfs/podman/storage"
```

`/mnt/btrfs` should be a btrfs filesystem with ≥ 40 GB free for the
diverse10 sweep at `n_branches=4`.

### 10.5 Kernel module

```bash
# Load vma_cherrypick (built alongside the in-tree criu).
sudo insmod /home/<user>/os4agent/criu/kernel_module/vma_cherrypick/vma_cherrypick.ko
ls /dev/vma_cherrypick   # must exist
```

### 10.6 Things explicitly out of scope here

- Outer `N independent rollouts × M branches` parallelism. v1 is one
  rollout at a time with branch-level parallelism.
- Live recording / video capture of branches.
- Adding a Podman provider to `OSWorld/desktop_env/providers/` (would
  require a different design and is not needed for s3_parallel).
- Closing the recursive-clone tfork gap (track upstream).
- a11y-tree and terminal observations. Screenshot-only on first cut.

---

## TL;DR (for the implementing agent)

Read **Part 4** to understand the contract. Read **Part 5** to
understand the container surface. Read **Part 6** and **Part 7** —
those are the code skeletons you'll mostly paste with minor edits.
Run the **Part 8** rungs in order; do not skip ahead.

The single load-bearing decision is **keep HTTP + use bridge networking
on the v2 toolchain** (Shape A in §3.2). The single most likely place
to fail is **`osworld-server` surviving CRIU restore** (Open Question
§9.1 / Rung 2). The single mitigation that matters most across rounds
is **`tfork → ckpt` fallback for `generation>0` sources** (§6.7).

Everything else is plumbing.
