#!/usr/bin/env python3
"""Smoke test for the production KVMImageManager live-clone path.

Uses an already-running source domain (Ubuntu0 by default) via the
`adopt()` API, fans out N clones in one round, verifies host-port
reachability, plants a per-clone marker and verifies pairwise isolation
(source can't see any marker; clone i sees only its own marker), then
shuts down all clones (leaves the source running).

Run as root (libvirt + bridge ops). Bypasses gui_agents.s3_parallel.agents
package __init__ so we don't need pytesseract & friends.

    sudo -E python3 gui_agents/s3_parallel/scripts/smoke_kvm_image_manager.py

Env knobs:
    SMOKE_SRC      libvirt domain name to use as source (default Ubuntu0)
    SMOKE_DIR      overlay/mem dir (default /mnt/kvm_spike_mem)
    SMOKE_BASE     base qcow2 (used by spawn(); not strictly required for
                   adopt-only smoke test — pass any existing qcow2)
    SMOKE_N        number of clones to fan out in one round (default 1).
                   Use 3 to exercise the IP/port/bridge allocator under
                   concurrency and verify pairwise filesystem isolation.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import types
import urllib.request


def _load(pkg: str, name: str, path: str):
    full = f"{pkg}.{name}"
    spec = importlib.util.spec_from_file_location(full, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS_DIR = os.path.join(os.path.dirname(HERE), "agents")

# Stub package to dodge agents/__init__.py heavy imports.
pkg = types.ModuleType("kvm_smoke_pkg")
sys.modules["kvm_smoke_pkg"] = pkg
mgr_mod = _load("kvm_smoke_pkg", "kvm_image_manager",
                os.path.join(AGENTS_DIR, "kvm_image_manager.py"))


def http_get(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def http_post_json(url: str, payload: dict, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _exec_cmd(url: str, cmd: str) -> dict:
    return http_post_json(url + "/execute", {"command": cmd, "shell": True})


def _has_marker(resp: dict, marker_path: str) -> bool:
    """True iff some line in the ls output names marker_path AND that line
    is not an error line. The output mixes per-file results, so a global
    'No such file' check would falsely poison present markers."""
    for line in resp.get("output", "").splitlines():
        if marker_path not in line:
            continue
        if "No such file" in line or "cannot access" in line:
            continue
        return True
    return False


def main() -> int:
    src_name = os.environ.get("SMOKE_SRC", "Ubuntu0")
    work_dir = os.environ.get("SMOKE_DIR", "/mnt/kvm_spike_mem")
    base = os.environ.get("SMOKE_BASE")  # not needed for adopt-only flow
    n_clones = int(os.environ.get("SMOKE_N", "1"))

    print(f"[smoke] src={src_name} work={work_dir} base={base} n={n_clones}")

    mgr = mgr_mod.KVMImageManager(
        base_qcow2=base,
        overlay_dir=work_dir,
        source_template_domain=src_name,
        ready_timeout=60,
    )

    print(f"[smoke] adopting {src_name}")
    src_rec = mgr.adopt(src_name)
    print(f"[smoke] source ip={src_rec.ip} mac={src_rec.guest_mac} "
          f"overlay={src_rec.overlay_path}")

    src_url = f"http://{src_rec.ip}:{src_rec.port}"
    print(f"[smoke] curl source {src_url}/platform -> {http_get(src_url + '/platform')}")

    round_tag = f"smoke{int(time.time()) % 100000}"
    print(f"[smoke] clone n={n_clones} round_tag={round_tag}")
    t0 = time.time()
    clones = mgr.clone(src_name, n_clones, round_tag)
    print(f"[smoke] clone() returned {len(clones)} records in {time.time()-t0:.1f}s")

    for i, c in enumerate(clones):
        print(f"  clone[{i}] id={c.vm_id} ep={c.ip}:{c.port} "
              f"bridge={c.bridge} host_ip={c.host_bridge_ip}")

    # Allocator collision checks.
    bridges = [c.bridge for c in clones]
    host_ips = [c.host_bridge_ip for c in clones]
    host_ports = [c.port for c in clones]
    if len(set(bridges)) != len(bridges):
        print(f"[smoke] FAIL: duplicate bridges: {bridges}")
        return 10
    if len(set(host_ips)) != len(host_ips):
        print(f"[smoke] FAIL: duplicate host bridge IPs: {host_ips}")
        return 11
    if len(set(host_ports)) != len(host_ports):
        print(f"[smoke] FAIL: duplicate host ports: {host_ports}")
        return 12

    try:
        # Each clone reachable, and source still reachable.
        for i, c in enumerate(clones):
            r = http_get(f"http://{c.ip}:{c.port}/platform")
            print(f"[smoke] clone[{i}] /platform -> {r.strip()}")
        print(f"[smoke] source /platform -> {http_get(src_url + '/platform').strip()}")

        # Plant a unique marker per clone.
        markers = []
        for i, c in enumerate(clones):
            marker = f"smoke-{round_tag}-c{i}-{int(time.time()*1000)%100000}"
            marker_path = f"/tmp/smoke_marker_{i}"
            markers.append((marker, marker_path))
            url = f"http://{c.ip}:{c.port}"
            r = _exec_cmd(url, f"echo {marker} > {marker_path}")
            print(f"  plant clone[{i}] {marker_path}={marker}: rc={r.get('returncode')}")

        # Pairwise check: clone[i] should see ONLY its own marker.
        all_paths = [m[1] for m in markers]
        for i, c in enumerate(clones):
            url = f"http://{c.ip}:{c.port}"
            r = _exec_cmd(url, f"ls {' '.join(all_paths)} 2>&1")
            out = r.get("output", "")
            print(f"  clone[{i}] sees: {out.strip()}")
            for j, mp in enumerate(all_paths):
                seen = _has_marker(r, mp)
                expected = (i == j)
                if seen != expected:
                    print(f"[smoke] FAIL: clone[{i}] marker[{j}]={mp} "
                          f"seen={seen} expected={expected}")
                    return 20 + i

        # Source must not see ANY clone marker.
        r = _exec_cmd(src_url, f"ls {' '.join(all_paths)} 2>&1")
        out = r.get("output", "")
        print(f"  source sees: {out.strip()}")
        for mp in all_paths:
            if _has_marker(r, mp):
                print(f"[smoke] FAIL: source saw clone-only marker {mp}")
                return 30

        print(f"[smoke] PASS (n={n_clones})")
        return 0
    finally:
        ids = [c.vm_id for c in clones]
        print(f"[smoke] shutdown clones: {ids}")
        mgr.shutdown(ids)
        print(f"[smoke] (source {src_name} left running, as adopted)")


if __name__ == "__main__":
    sys.exit(main())
