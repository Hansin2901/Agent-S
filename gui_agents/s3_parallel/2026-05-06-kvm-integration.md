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

> **Status (2026-05-06):** validated end-to-end by `scripts/spike_live_clone.py`.
> Two libvirt domains running concurrently from one fork point. See §10 for the
> exact dead end the spike ruled out and the binary patch that worked.

Live disk+memory external snapshot, then **binary-patch the embedded XML in a
per-clone copy of the memory dump**, then plain `virsh restore`:

```bash
# 1) Atomic snapshot of running source. Source keeps running on a new overlay.
virsh snapshot-create-as <src> r<round> \
  --diskspec vda,file=/path/<src>.r<round>.qcow2,snapshot=external \
  --memspec  file=/path/<src>.r<round>.mem,snapshot=external \
  --atomic --no-metadata

# 2) For each clone i in 1..N:
cp /path/<src>.r<round>.mem /path/<src>-clone<i>.mem
qemu-img create -f qcow2 -F qcow2 \
  -b /path/<frozen-source-disk>.qcow2 \
  /path/<src>-clone<i>.qcow2

# Patch the embedded domain XML inside <src>-clone<i>.mem in place:
#   - new <name>, new <uuid>
#   - new <disk source file=...> pointing at the clone's overlay
#   - (optional) new <interface source bridge=...> attaching to a per-clone bridge
# The save-image format is "LibvirtQemudSave" v2:
#   bytes 0..15  : magic "LibvirtQemudSave"
#   bytes 16..19 : u32 version (=2)
#   bytes 20..23 : u32 data_len  (XML region size)
#   bytes 24..27 : u32 was_running
#   bytes 28..31 : u32 compressed
#   bytes 32..35 : u32 cookie_offset (offset of <cookie> within data region)
#   bytes 36..91 : u32[14] unused
#   bytes 92..(92+data_len) : domain XML \x00 cookie XML \x00 NUL-padding
#   bytes (92+data_len)..   : qemu migration stream (untouched)
# The data region has tens of KB of NUL slack, so we keep data_len fixed and
# rewrite within. Update bytes 32..35 to the new cookie_offset = len(new_xml)+1.

virsh restore /path/<src>-clone<i>.mem --running   # NO --xml flag
```

After step 2, `clone<i>` wakes up mid-execution with the source's RAM/CPU state
at snapshot time, with its own disk overlay backed by the just-frozen disk file.
Source continues uninterrupted on its own post-snapshot overlay.

**Why no `--xml` override:** `virsh restore --xml` and `virsh save-image-define
--xml` both enforce that the override XML's `<name>` and `<uuid>` equal the
*embedded* XML's. There is no flag to disable this check. The binary-patch
approach sidesteps the check by making the embedded XML itself carry the
clone's identity from byte zero.

**Why not `virsh save-image-edit`:** virsh dumps the embedded XML, runs
`$EDITOR`, then re-parses through libvirt's XML serializer (which round-trips
to a canonical form, dropping comments/whitespace) and pipes to
`save-image-define` internally — which then rejects identity changes. So
`save-image-edit` is just a thin wrapper around the same equality check.
Spiked + ruled out.

**For round k+1:** the round-k winner becomes the new source. Take a new
snapshot, generate `N` more clones from THAT. Chain depth grows by one overlay
layer per round. qemu walks it natively.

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

4. **Per-clone bridge isolation, NOT per-clone IP. (Verified 2026-05-06, see §9.4.)** A live-restored clone wakes up believing its NIC has the source's MAC and IP — that state is in the migration stream and we can't change it without rebooting the guest. Putting two clones on the same bridge (default `virbr0`) causes ARP/MAC-table flap (the spike confirmed: vnet11 advertised both source and clone MACs simultaneously). The fix is per-clone L2 isolation:
   - Plain Linux bridge per clone (`vbr-cloneN`), created with `ip link add ... type bridge`. No libvirt `<network>` wrapper needed — `<interface type='bridge'>` in the patched domain XML attaches qemu's tap into it.
   - Host-side `/32` IP on the bridge in the same subnet (e.g. `192.168.122.249/32` for the spike). Avoids conflicting with virbr0's `/24` route while still being a valid src IP from the clone's routing-table perspective (any 192.168.122.X looks locally connected).
   - `rp_filter=2` (loose) on the bridge AND on `all`. Reply traffic from the clone arrives on the per-clone bridge, but the host's main route to 192.168.122.0/24 is via virbr0 — strict rp_filter would drop returns as martians.
   - Static ARP entry `ip neigh replace <src_ip> lladdr <source_MAC> dev <bridge> nud permanent` so the host kernel doesn't ARP for the clone's IP (no host IP would respond on its segment anyway, and we want to short-circuit the resolution).
   - Per-clone TCP proxy bound to the bridge with `SO_BINDTODEVICE`: `socket.setsockopt(SOL_SOCKET, SO_BINDTODEVICE=25, "vbr-cloneN")`. Forces the kernel to egress on this specific bridge regardless of routing table; without it, the proxy's connect() to 192.168.122.198 would route via virbr0 and hit the source instead. Listens on a unique loopback port per clone (`localhost:28001+i`) — that's how the orchestrator addresses clones.
   - Production gotcha: virbr0's default dnsmasq pool is .2-.254. Shrink it to .2-.200 and reserve .201+ as host-side IPs for per-clone bridges, otherwise a future VM may DHCP-lease an IP we've assigned to a bridge.
   - Static DHCP binding (originally planned) is unnecessary in this design — the clone never DHCPs because its lease is in the migration stream, and the host-side bridge has no DHCP server. It would matter only if a clone's networking was reset post-restore.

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
| `clone_vm(handle, n)` | Snapshot source (disk+memory, atomic external), then for each clone: copy mem dump, binary-patch its embedded XML (new name/uuid/disk/bridge), `qemu-img create` overlay backed by the now-frozen source disk, `virsh restore` the patched mem dump. Returns N new handles. Source unchanged. |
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

## 9) Spike findings (2026-05-06)

Spike script: `scripts/spike_live_clone.py`. Run against a live `src-test`
domain on `qemu:///system`, libvirt 10.0.0, qemu 8.2.2.

- **Snapshot.** `virsh snapshot-create-as ... --memspec ... --diskspec ... --atomic
  --no-metadata` produced a ~4 GB memory dump and a ~200 KB disk-pivot overlay.
  Source ran uninterrupted.
- **Filesystem ownership.** libvirtd ran qemu as root for the snapshot, so the
  emitted memdump landed `root:root 0600` and the new disk overlay landed
  `libvirt-qemu:kvm 0600`. For the spike we chmodded by hand. For production,
  set `dynamic_ownership = 1` and `user = libvirt-qemu, group = kvm` in
  `/etc/libvirt/qemu.conf` so files land readable to the kvm group, then run
  `KVMImageManager` as a user in `kvm`.
- **`virsh save-image-edit` is a dead end.** Confirmed by adding a comment via
  a custom `EDITOR`: virsh said `"State file edited."` but the actual file
  was unchanged (first 4 KB byte-identical to original). The XML round-trip
  through libvirt's parser drops comments and whitespace-only edits, so the
  re-serialized XML matches the original and virsh skips the write. A real
  identity-changing edit (`<name>`/`<uuid>`) gets rejected by the equality
  check buried in `save-image-define` and silently aborts in the same code
  path. **Don't try to use `save-image-edit` for this.**
- **Binary patch works.** The save-image format is documented in §3 above.
  Rewriting `<name>`, `<uuid>`, `<disk source file>` (and the `cookie_offset`
  field at byte 32) in a per-clone copy of the memdump is enough — `virsh
  restore mem.bin` (no `--xml`) accepts it and brings up the clone as a brand
  new domain.
- **Concurrent clone alongside source.** After the patch, `virsh restore`
  succeeded with `src-test` still running. Both qemu processes were live
  (different PIDs, UUIDs, MACs at the libvirt level, different disk
  overlays). `virsh list` showed `src-test` and `clone-spike` simultaneously.
- **MAC handling has a wrinkle.** Changing `<interface><mac>` in the embedded
  XML changed the *tap-side* MAC but the in-guest virtio-net device kept the
  source's MAC (it's part of the migration stream). The bridge MAC table on
  vnet11 advertised both addresses. Inert as long as each clone is on its own
  L2 segment; ARP-disastrous on a shared bridge. **Conclusion: per-clone
  bridge isolation is mandatory** (see §5.4), and there's no value in
  changing the libvirt-side MAC since the guest won't honor it.
- **Reachability.** With source and clone on the shared `virbr0` (no bridge
  isolation yet), `curl http://192.168.122.250:5000/platform` returned 200
  `Linux` from one of the two — whichever had won the MAC flap most
  recently. Confirms OSWorld's HTTP server survives the live-restore. The
  host-side reachability problem is purely a networking/L2 issue and is the
  next thing to build on top of the working clone primitive.
- **Recursive (clone-of-clone) verified at depth 2.** After confirming round-1
  fidelity, planted a *second* round of state inside `spike-cloneA`
  (`/tmp/spike_marker_round1` + a distinct sentinel `R1_SENTINEL_...` at
  PID 4699), snapshotted cloneA, binary-patched a round-2 clone
  `spike-cloneB`, and restored it. Inside cloneB:
    - Round-0 marker `/tmp/spike_marker` and sentinel PID 4665 (planted in
      Ubuntu0 before r1) — present and alive.
    - Round-1 marker `/tmp/spike_marker_round1` and sentinel PID 4699
      (planted in cloneA between r1 and r2) — present and alive.
  Disk backing chain at depth 2: `cloneB.qcow2 → spike-cloneA.qcow2 →
  Ubuntu0.spike.qcow2 → Ubuntu0.qcow2` (4 layers, qemu walks them natively).
  No flattening, no `blockcommit`. The orchestrator's
  "round-k winner becomes round-(k+1) source" pattern is supported by the
  primitive end-to-end.
- **Memory + disk fidelity (cross-checked end-to-end).** Planted state in
  source `Ubuntu0` *before* snapshot:
    - `/tmp/spike_marker` → unique string `ubuntu0-spike-1778098371-174938`
    - background `setsid bash -c 'exec -a SPIKE_SENTINEL_<marker> sleep 999999' &` →
      PID 4665, distinctive argv[0]
  Snapshot (memdump 3.1 GB, atomic), binary-patch the embedded XML for the
  clone, `virsh save Ubuntu0` so source isn't competing for the IP, then
  `virsh restore Ubuntu0-clone-spike.mem`. Inside the clone:
    - `cat /tmp/spike_marker` returned the exact planted string
    - `pgrep -af SPIKE_SENTINEL` returned **PID 4665**, identical command line
    - System uptime advanced from 20:14 (source) to 20:15 (clone, ~25 s wall
      time later) — clone resumed mid-execution rather than cold-booting
  The clone forked the source's process tree, file descriptors, sleep timer,
  and on-disk inode (393639). Then destroyed the clone and `virsh restore
  Ubuntu0.resume.mem` — Ubuntu0 came back with the same PID 4665 alive,
  marker file intact. Live cloning preserves both volatile and persistent
  state with full fidelity.

### 9.4 Per-clone bridge networking — verified end-to-end

Replaces the source-suspension hack from §9 (memory + disk fidelity test).
Source and clone now run **simultaneously**, both reachable, neither aware
of the other.

Setup (single clone alongside source — see
`scripts/spike_test_per_clone_bridge.sh`):

1. `ip link add vbr-u0net type bridge && ip link set vbr-u0net up` (no STP,
   forward_delay=0). No libvirt `<network>` wrapper.
2. `ip addr add 192.168.122.249/32 dev vbr-u0net` — host-side IP, /32.
3. `sysctl net.ipv4.conf.vbr-u0net.rp_filter=2` (and `all.rp_filter=2`).
4. `virsh snapshot-create-as Ubuntu0 ... --diskspec ... --memspec ...
   --atomic --no-metadata` — disk pivot + memory dump.
5. Binary-patch the saved-image's embedded XML: rewrite name/uuid/disk
   source, set `<interface type='bridge'><source bridge='vbr-u0net'/>`,
   and **strip all `<backingStore>` elements** so libvirt re-walks the
   chain at restore time and grants apparmor access to every backing file.
   (Without the strip, partial chains in the patched XML cause
   `Could not open '.../Ubuntu0.qcow2': Permission denied` from qemu.)
6. `virsh restore u0net.mem --running` — clone boots into vbr-u0net.
7. `ip neigh replace 192.168.122.198 lladdr 52:54:00:44:99:93 dev vbr-u0net
   nud permanent` — static ARP, host kernel skips resolution.
8. Run TCP proxy on `127.0.0.1:28001` with `SO_BINDTODEVICE=vbr-u0net` →
   forwards to `192.168.122.198:5000`. Without bindtodevice the connect
   would route via virbr0 and hit the source.

Verification (test 6):

| Probe | Expected | Result |
|---|---|---|
| `curl http://192.168.122.198:5000/platform` | source via virbr0 | `Linux` |
| `curl http://127.0.0.1:28001/platform` | clone via vbr-u0net | `Linux` |
| Plant `/tmp/clone_only` via clone's :28001 | succeeds | hostname `user-virtual-machine`, marker written |
| `ls /tmp/clone_only` via source's :5000 | absent | `No such file or directory` |
| `ls /tmp/clone_only` via clone's :28001 | present | `-rw-r--r-- 1 user user 23 ... /tmp/clone_only` |

So source and clone are **independent VMs** despite both believing they
have IP 192.168.122.198 and MAC 52:54:00:44:99:93. The host's per-clone
bridge + bindtodevice proxy is the disambiguation layer.

**Non-obvious gotchas surfaced by the spike:**

- *Botched cleanup unlinks source's pivoted disk.* `cmd_snapshot` pivots
  the SOURCE onto the new disk file. If a test cleanup `rm -f`s that file
  while qemu still has it open, source keeps running on a deleted-but-open
  inode and every subsequent save/snapshot fails with
  `bdrv_inactivate_all() failed (-1)`. Recovery: `virsh blockcopy --shallow
  --reuse-external --pivot --transient-job` to a new file (qemu reads
  through the open fd, no path resolution required).
  Prevention: unique TAG per run + cleanup contract that refuses to touch
  source artefacts. See `cmd_cleanup` and the spike test script.
- *Partial `<backingStore>` chains break apparmor.* Libvirt builds the
  apparmor profile from the XML chain it can see, but generates the qemu
  `-blockdev` args by walking qcow2 metadata physically. If the XML has a
  truncated chain, qemu opens files apparmor doesn't allow → permission
  denied at restore. Mitigation: strip backingStore from the patched XML;
  libvirt re-walks the qcow2 chain itself and writes the full profile.
- *DHCP-pool collisions on host-side bridge IPs.* `virbr0`'s default
  dnsmasq serves .2-.254. Picking a host IP for `vbr-cloneN` from this
  range risks future DHCP conflicts. Production should shrink the pool
  (e.g. .2-.200) and reserve .201+ for clone bridges.
- *Port collisions.* On this host conmon/podman occupies 15001+. The spike
  defaults to 28001+ and pre-checks port availability in `cmd_attach`.

## 11) Production wiring — verified end-to-end (2026-05-06)

The primitive in §3 + the bridge isolation in §9.4 are now wired into the
orchestrator's production code path. The "is this real" question from
§8 verification ladder is answered yes.

### 11.1 Files in place

| File | Status | Role |
|---|---|---|
| `gui_agents/s3_parallel/agents/kvm_image_manager.py` | rewritten | Live-clone manager: snapshot + binary patch + per-clone bridge + restore + proxy. Replaces the cold-boot disk-only fallback. Public API: `spawn`, `adopt`, `clone`, `shutdown`, `get_ip`, `get_endpoint`, `wait_ready`. |
| `gui_agents/s3_parallel/agents/kvm_proxy.py` | new | Standalone bridge-bound TCP proxy spawned per clone (`SO_BINDTODEVICE`-pinned upstream). |
| `gui_agents/s3_parallel/agents/kvm_vm_interface.py` | updated | `VMInterface` adapter. `_controller()` reads `rec.port`. Constructor takes `adopt_source_name=` so `spawn_vms(1)` adopts an existing libvirt domain instead of booting fresh. |
| `gui_agents/s3_parallel/scripts/smoke_kvm_image_manager.py` | new | Standalone smoke driver. `SMOKE_N` env var controls fan-out width. |
| `osworld_setup/s3_parallel/run_parallel_kvm.py` | wired | ParallelOrchestrator runner. New `--adopt_existing_source <domain>` flag for round-0 adoption; `--kvm_base_qcow2` now optional when adopting. |
| `osworld_setup/s3_parallel/run_orchestrator_smoke.sh` | new | End-to-end wrapper. Defaults to OpenAI for both worker and grounding (uses `OPENAI_API_KEY`), `n_branches=2 depth=2 max_steps=4`. |

### 11.2 Verification evidence

- **§8 step 3 — n=3 concurrent siblings PASS**:
  `sudo -E SMOKE_N=3 ./scripts/smoke_kvm_image_manager.py` produced three
  clones with disjoint allocators (`vbr-fa866f7c`/`a3e83ec2`/`2fc3930a`,
  host IPs `.201/.202/.203`, ports `28001..3`), `clone()` returned in
  ~38–42 s. Pairwise filesystem isolation verified: each clone sees only
  its own `/tmp/smoke_marker_<i>`; source sees none.
- **§8 step 5 — shutdown reclaim PASS**: clones reaped, bridges deleted,
  overlays + memdumps unlinked, source untouched.
- **§8 step 6 — orchestrator e2e PASS** via
  `run_orchestrator_smoke.sh` against `os/e0df059f...` ("rename a
  directory"):
  - Round 0 (`cr1-`): Ubuntu0 adopt → clone → 2 branches in
    `ThreadPoolExecutor` → both made screenshot + a11y HTTP calls
    sub-millisecond apart against their respective endpoints
    (`192.168.122.198:5000` vs `127.0.0.1:28001`) → ToT winner
    selected → loser shutdown.
  - Round 1 (`cr2-`): **clone-of-clone** — the round-0 winner clone
    snapshotted and produced a round-1 sub-clone. Confirms recursive
    cloning through the orchestrator at depth 2.
  - The worker LLM (gpt-4o-mini) actually executed
    `mv todo_list_Jan_1 todo_list_Jan_2` in the clone with `returncode=0`
    — the task was performed inside an isolated branch.
  - Final shutdown: `releasing adopted VM Ubuntu0 (not destroying)`
    fired correctly via the new `_VMRecord.owned=False` gate; the
    sub-clone was reaped; Ubuntu0 left running.

### 11.3 Required host hardening (one-time, not yet applied)

These are operational settings the spike papered over with `chmod` and
range-collision avoidance. They should be applied before running
parallel rollouts at scale or as a non-root user.

**a) `/etc/libvirt/qemu.conf`** — make memdumps land readable to the
`kvm` group so the manager can run as a regular user in `kvm`:

```ini
# /etc/libvirt/qemu.conf
user = "libvirt-qemu"
group = "kvm"
dynamic_ownership = 1
```

Then `systemctl restart libvirtd` and ensure the runner's user is in
`kvm`. After this, the `_chmod_world_read` hack inside
`KVMImageManager` is still safe but unnecessary on standard chains.

**b) Shrink `virbr0`'s dnsmasq pool** so guests can't lease the
`.201–.230` host bridge IPs we hand out per clone. Run:

```bash
sudo virsh net-edit default
# In the <ip> block, replace the dnsmasq <range> with:
#   <range start='192.168.122.2' end='192.168.122.200'/>
sudo virsh net-destroy default && sudo virsh net-start default
```

Verify with `sudo virsh net-dumpxml default | grep range`. Existing
leases survive the destroy/start cycle if you leave virbr0 itself up.
Until this is applied, the manager's `_alloc_host_ip` probes
`ip neigh` to skip in-use IPs, which is best-effort under concurrent
DHCP.

### 11.4 Known follow-ups (deferred, non-blocking)

- **Outbound traffic from clones doesn't work.** The per-clone bridge
  has only a `/32` host IP; clones see no gateway in their (frozen)
  routing table that's reachable on the new bridge. Inbound (host-side
  connect via the bridge-bound proxy) is the only validated direction.
  If a task requires the guest to reach external services, reuse the
  source's virbr0 path or add a NAT rule per bridge. Out of scope for
  the orchestrator's current usage (it only initiates host→guest HTTP).
- **`_VMRecord` chain_files leak for adopted sources.** Each round
  appends a new pivoted overlay onto `Ubuntu0.chain_files`; on
  shutdown we skip cleanup because `owned=False`. Long-running
  orchestrators across many tasks will accumulate qcow2 files on
  disk. Consider periodic `virsh blockcommit --shallow` to flatten
  the source's chain back down, or a separate cleanup pass.
- **Allocator persistence.** `_used_host_ips` / `_used_host_ports` are
  in-process sets; if multiple `KVMImageManager` instances run on the
  same host (e.g. parallel runners) they could double-allocate. Today's
  fallback is `_ip_is_in_use_on_host` / `_port_is_in_use` host-state
  probes. A small file-locked allocator under `/var/lib/s3_parallel/`
  would harden this.
- **No automatic `spawn()` smoke yet.** Round-0 is exercised only via
  `adopt()`. A fresh-spawn smoke (boot a new VM from a clean qcow2
  base, run one clone, shut down) is needed before we trust the
  cold-boot path equivalently.
- **ToT selector temperature/judgement quality.** Smoke ran with
  gpt-4o-mini for both worker and grounding to validate the loop. UI
  grounding accuracy is poor at this model tier; production runs
  should swap GROUND_PROVIDER to a real visual grounding model
  (UI-TARS or equivalent) once the local vllm endpoint is stable
  again.

## 10) Reference: what the podman concrete plan says that's KVM-irrelevant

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
