# KVM VM Backend Integration — Plan

> Companion to:
> - `gui_agents/s3_parallel/2026-05-04-podman-vm-integration.md` (abstract context, podman-flavored)
> - `gui_agents/s3_parallel/2026-05-05-podman-integration-concrete.md` (concrete podman/CRIU plan)
> - `gui_agents/s3_parallel/parallel_design.md` (canonical orchestrator spec)

**Status:** Pre-implementation, scope locked.
**Scope:** Plug a KVM/libvirt-backed VM provider into `s3_parallel`'s `VMInterface` so the orchestrator can do live branch fan-out against KVM VMs.
**Out of scope:** OSWorld's `Provider`/`VMManager` abstraction. That is addressed by a separate plan in OSWorld at `desktop_env/providers/2026-05-06-kvm-provider-plan.md` and is independent of this work.

---

## 1) What we are doing

The s3_parallel orchestrator (`agents/parallel_orchestrator.py`) needs a backend that can:

- Start a fresh source VM at round 0,
- Live-clone the running source `N` times each round,
- Run all branches concurrently against the OSWorld in-VM HTTP server,
- Tear down losers and persist the winner to seed the next round.

KVM/libvirt natively supports external disk+memory snapshots and live restore of saved state into new domains. That is our cloning primitive. No CRIU, no custom kernel modules, no container-runtime constraints.

---

## 2) What from the podman docs DOES and DOES NOT transfer

The two podman docs encode podman/CRIU/tfork constraints. **Most do not apply to KVM.** This table is the authoritative re-evaluation. When the implementer reads the podman docs, they should treat anything outside the "carries over" list as podman-specific noise.

### Carries over (true regardless of backend)

- The six-method `VMInterface` contract in `agents/vm_interface.py:11-30`.
- The semantic spec in `parallel_design.md` §2 / §6.2: `clone_vm(source, k)` returns runtime-equivalent copies, source survives, `step` returns `(obs, reward, done, info)` with `obs["screenshot"]` as PNG bytes, `shutdown` is idempotent.
- Reuse `desktop_env.controllers.python.PythonController` for `make_branch_env(handle).controller`. Keeps `gui_agents/s3` grounding code untouched.
- The structure: a separate `*VMInterface` adapter + image-management module, no edits to the orchestrator.

### Does NOT carry over (drop everything in this list when building KVM)

| Podman-doc claim | Why it doesn't apply to KVM |
|---|---|
| `tini` PID 1 / single-process container | KVM runs a full guest kernel; we don't care what's inside |
| No `VOLUME`, no bind mounts, single task tree | qemu snapshot is at the block-device level, not process-tree level |
| `_quiesce_source` (`pod_exec(... 'true')`) | qemu's `--atomic` snapshot drains pending I/O at the block layer |
| `TFORK_INIT_ONLY=1`, `vma_cherrypick`, btrfs storage driver, custom CRIU build | All CRIU-specific |
| `--tcp-established`, in-flight socket dump skips | qemu snapshots capture full kernel state including sockets |
| `fs.nr_open` sysctl, `kernel.io_uring_disabled=2`, runc-vs-crun | Container-runtime concerns |
| `--network=none`, per-clone `--publish 808x:8080` port juggling | libvirt NAT gives each domain its own IP on `192.168.122.0/24`; ports stay default |
| `--copies=N` dispatcher, `podman exec` channel, no HTTP server in container | OSWorld HTTP server on port 5000, talked to via `PythonController` |
| "Recursive clone broken" (CRIU `pivot_root`/mount-id bug) | qemu walks backing chains natively; recursion is overlay-of-overlay |
| GTA `agent.py` / `bench.py` patterns | Different agent stack |

---

## 3) KVM clone primitive

Live disk+memory external snapshot, then restore into a new domain:

```bash
# 1) Atomic snapshot of running source. Source keeps running on a new overlay.
virsh snapshot-create-as <src> r<round> \
  --diskspec vda,file=/path/<src>.r<round>.qcow2,snapshot=external \
  --memspec  file=/path/<src>.r<round>.mem,snapshot=external \
  --atomic

# 2) For each clone i in 1..N:
qemu-img create -f qcow2 -F qcow2 \
  -b /path/<previous-active>.qcow2 \
  /path/<src>-clone<i>.qcow2

#    Generate domain XML for clone (unique name, MAC, UUID; same hardware).
#    Restore the memory dump into the new domain:
virsh restore /path/<src>.r<round>.mem \
  --xml /path/<src>-clone<i>.xml --running
```

After step 2, `clone<i>` wakes up mid-execution with the source's RAM/CPU state at snapshot time, with its own disk overlay backed by the just-frozen disk file. Source continues uninterrupted on its own post-snapshot overlay.

**For round k+1:** the round-k winner becomes the new source. Take a new snapshot, generate `N` more clones from THAT. Chain depth grows by one overlay layer per round. qemu walks it natively.

---

## 4) File-by-file scope

### 4.1 New files

**`agents/kvm_image_manager.py`** — pure libvirt/qcow2 operations. No knowledge of `VMInterface`. This is the "extra image management file" requested by the user. Public API:

```python
class KVMImageManager:
    def __init__(
        self,
        base_qcow2: str,
        overlay_dir: str,
        libvirt_uri: str = "qemu:///system",
        storage_pool: str = "s3_parallel_overlays",
    ): ...

    def spawn(self, name: str) -> "_VMRecord":
        """Boot a fresh VM cloned from base. Returns once OSWorld /platform responds 200."""

    def clone(self, source_id: str, n: int, round_tag: str) -> List["_VMRecord"]:
        """Live external disk+memory snapshot of source + N memory-restored clones.
        Source unchanged."""

    def shutdown(self, vm_ids: List[str]) -> None:
        """Idempotent destroy + undefine + delete overlay/mem files."""

    def wait_ready(self, ip: str, timeout: float = 90.0) -> None: ...
    def get_ip(self, vm_id: str) -> str: ...
```

Internals: `subprocess`/`virsh` wrappers, domain-XML templating from a single source dump, MAC/UUID rewriting, libvirt storage pool registration for AppArmor friendliness, file ownership / `o+r` handling.

**`agents/kvm_vm_interface.py`** — thin adapter implementing `VMInterface`. Delegates spawn/clone/shutdown to `kvm_image_manager`. Wraps `desktop_env.controllers.python.PythonController` for `make_branch_env`. Forwards step actions through the controller, special-cases `WAIT`/`DONE`/`FAIL` like `DesktopEnv.step` does.

### 4.2 Optional new file

**`osworld_setup/s3_parallel/run_parallel_kvm.py`** — runner that wires `KVMVMInterface` into `ParallelOrchestrator` and loops over a test meta JSON. Defer if scope creep.

### 4.3 Unchanged

- `agents/vm_interface.py` (the ABC)
- `agents/parallel_orchestrator.py` (orchestrator)
- `agents/branch_agent.py`
- `agents/tot_agent.py`
- All `osworld_setup/s3/run_*.py` runners
- All `gui_agents/s3/**`

---

## 5) KVM-specific design decisions

1. **Disk + memory snapshots, always.** Use `--diskspec ...,snapshot=external --memspec ...,snapshot=external --atomic`. No disk-only mode. Reason: clones must resume mid-execution, not cold-boot.

2. **External only, source undisturbed.** No internal QCOW2 snapshots, no `virsh save` of the source, no `blockcommit` on the source. Aligned with the user's durable snapshot-vocabulary preference.

3. **Recursive cloning, no flattening.** Each round's winner becomes the next round's source. Chain grows by one overlay per round. qemu handles arbitrary depth at the file-format level.
   - **Risk:** Ubuntu's AppArmor wrapper around libvirt regenerates per-VM profiles when chains get deep, and may not whitelist all backing files in the chain on first try. Observed failure: `Could not open '/path/to/base.qcow2': Permission denied` from qemu monitor at start time.
   - **Primary mitigation:** register a libvirt **storage pool** covering the overlay directory. Pool-managed volumes get pre-whitelisted in per-VM AppArmor profiles.
   - **Heavier hammer:** `security_driver = "none"` in `/etc/libvirt/qemu.conf` (host policy change; only if the pool approach falls over).

4. **Per-clone IP via libvirt NAT.** Each VM gets its own address on `192.168.122.0/24`. OSWorld port stays 5000 on every clone. No host-side port mapping math.

5. **Reuse `PythonController`.** The OSWorld in-VM HTTP server is the same regardless of hypervisor. `PythonController(vm_ip, server_port=5000)` works.

6. **Cost expectations.**
   - Disk pivot: sub-second per snapshot.
   - Memory dump: ≈ used RAM. For a 4 GB allocation, a few seconds to write to SSD.
   - Per-round latency for `N=3..5` clones: ~5–15 s, dominated by memory dump + N × `virsh restore`.
   - Per-clone disk: starts small (overlay), grows with writes.
   - Per-round disk: one memory dump (~GB) + N overlays + 1 source-overlay = O(GB) per round.
   - **Disk hygiene:** `shutdown_vms` must delete loser overlays AND the round's memory dump (after all clones are restored, the memdump can be deleted — it's only needed during restore).

---

## 6) The six methods, mapped

| `VMInterface` method | KVM mapping |
|---|---|
| `spawn_vms(n)` | For round-0 seeding, n=1: `KVMImageManager.spawn("source")`. n>1 not exercised today. |
| `clone_vm(handle, n)` | Snapshot source (disk+memory), then `qemu-img create` overlays + `virsh restore` each. Returns N new handles. Source unchanged. |
| `make_branch_env(handle)` | Returns small adapter exposing `.controller` = `PythonController(vm_ip=record.ip, server_port=5000)`. |
| `get_observation(handle)` | HTTP GET `<ip>:5000/screenshot`, return `{"screenshot": <png_bytes>}`. |
| `step(handle, action_code)` | Forward to `PythonController.execute_python_command`. Handle `WAIT`/`DONE`/`FAIL` per `DesktopEnv.step`. Return `(obs, 0.0, False, {})`. |
| `shutdown_vms(handles)` | `virsh destroy` + `virsh undefine` + delete overlay files. Idempotent. |

---

## 7) Open questions (resolve while implementing)

1. Storage pool location: should overlay files live under `/var/lib/libvirt/images/` (default pool) or a project-local dir registered as a custom pool? Project-local is cleaner; default avoids pool bootstrapping.
2. Memory dump retention: keep one round back, or delete immediately after all clones are restored?
3. Domain XML templating: dump the source's XML each round and mutate, or maintain an XML template alongside `kvm_image_manager.py`? Dump-and-mutate is more faithful but slower per round.
4. Should `shutdown_vms` be parallel? `virsh destroy` is sub-second so probably no win.
5. Health check: is HTTP 200 on `/platform` strict enough, or also wait for `/screenshot` to return non-empty PNG?
6. AppArmor: do we hit it on first run, or only on chain depth ≥ N? Need to test.

---

## 8) Verification ladder

1. `KVMImageManager.spawn` — boot one fresh VM from base. Assert `/platform` returns 200.
2. `KVMImageManager.clone` with `n=1` — clone a running VM once. Assert clone is reachable, sees same on-disk state, has its own IP.
3. `KVMImageManager.clone` with `n=3` — three siblings concurrently reachable.
4. Recursive clone — round-1 winner cloned into round-2 children. Chain depth 2 across two rounds. Watch for AppArmor.
5. `KVMImageManager.shutdown` — destroy 3 clones, verify host disk reclaimed, source still healthy.
6. `KVMVMInterface` end-to-end — wire into `ParallelOrchestrator.run(instruction)` with `n_branches=2, depth=2, max_steps=4` on a tiny task.

---

## 9) Reference: what the podman concrete plan says that's KVM-irrelevant

For the implementer who reads `2026-05-05-podman-integration-concrete.md`:

- §1 (How GTA integrates podman) — entirely podman/CRIU. Skip.
- §2 (Hiccups from `criu_integration_v2`) — CRIU debugging arc. Skip.
- §3 (Mapping GTA → webtop-kde:osworld) — container-image surgery. Skip.
- §4 (The contract) — same contract; cross-reference fine.
- §5 (Container-side configuration) — podman-specific. The KVM equivalent is the OSWorld in-VM server already running on port 5000 — see `OSWorld/desktop_env/server/`.
- §6 (`PodmanVMInterface` skeleton) — replace with `KVMVMInterface` per §4.1 of THIS doc.
- §7 (`run_parallel_podman.py`) — replace with `run_parallel_kvm.py` per §4.2 of THIS doc.
- §8 (Verification ladder) — overall pattern useful; specific commands change to `virsh`-flavored.
- §9 (Open questions for podman) — replace with §7 of THIS doc.
- §10 (Repo / branch / SHA pinning) — supersede with: this work proceeds on `Agent-S:kvm` branched from `os4agents`. KVM provider work in OSWorld is on `OSWorld:kvm` branched from `main`.
