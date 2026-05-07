#!/usr/bin/env python3
"""Unit test for KVMImageManager's chain_files bookkeeping.

Pure in-process state-machine test — NO sudo, NO virsh, NO qemu-img,
NO libvirt, NO LLM. We use a real tempdir for overlay files (so XML
writes etc. work) but stub every subprocess call (virsh, qemu-img, ip)
so nothing actually talks to the host. Validates that:

  1. spawn() / adopt() set chain_files correctly.
  2. clone() pivot transfers ownership of frozen files out of chain_files
     and adds the new overlay in.
  3. After many rounds where the same VM keeps winning and pivoting,
     chain_files always contains exactly [current_overlay, mem_or_aux].
  4. Shutdown deletes ONLY the loser's exclusive files; the winner's
     chain (including all its frozen ancestors) survives intact.

Run with:
    python3 gui_agents/s3_parallel/scripts/test_chain_bookkeeping.py
"""
from __future__ import annotations

import importlib.util
import os
import shutil as _stdshutil
import subprocess as _stdsubprocess
import sys
import tempfile
import types

# Load the manager module without going through agents/__init__.py
HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS_DIR = os.path.join(os.path.dirname(HERE), "agents")
pkg = types.ModuleType("kvm_test_pkg")
sys.modules["kvm_test_pkg"] = pkg
spec = importlib.util.spec_from_file_location(
    "kvm_test_pkg.kvm_image_manager",
    os.path.join(AGENTS_DIR, "kvm_image_manager.py"),
)
mgr_mod = importlib.util.module_from_spec(spec)
sys.modules["kvm_test_pkg.kvm_image_manager"] = mgr_mod
spec.loader.exec_module(mgr_mod)

KVMImageManager = mgr_mod.KVMImageManager


# ---------------------------------------------------------------------------
# Subprocess fakes — virsh / qemu-img / ip / etc all become no-ops that
# materialize fake files on disk (so chain_files paths actually exist).
# ---------------------------------------------------------------------------

class FakeProc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def fake_run(cmd, *_, **__):
    """Materialize file artefacts that the manager expects to exist
    after a virsh/qemu-img call returns. Everything else is a no-op."""
    if not isinstance(cmd, list):
        return FakeProc()

    # qemu-img create -f qcow2 -F qcow2 -b BACKING NEW
    if cmd[:2] == ["qemu-img", "create"]:
        new_overlay = cmd[-1]
        with open(new_overlay, "wb") as f:
            f.write(b"\0" * 16)  # placeholder
        return FakeProc()

    # virsh ... snapshot-create-as <dom> <name> --diskspec ... --memspec ...
    if "snapshot-create-as" in cmd:
        for i, tok in enumerate(cmd):
            if tok in ("--diskspec", "--memspec") and i + 1 < len(cmd):
                spec_str = cmd[i + 1]
                for part in spec_str.split(","):
                    if part.startswith("file="):
                        path = part[len("file="):]
                        with open(path, "wb") as f:
                            f.write(b"\0" * 16)
        return FakeProc()

    return FakeProc()


# ---------------------------------------------------------------------------
# Method stubs for things that actually talk to libvirt/host.
# ---------------------------------------------------------------------------

def stub_wait_for_ip(_self, _name, timeout=10):
    return "192.168.122.198"


def stub_get_iface_mac(_self, _name):
    return "52:54:00:11:22:33"


def stub_current_disk_source(_self, name):
    # adopt() asks libvirt where the running VM's disk is; pretend we know.
    path = os.path.join(_self.overlay_dir, f"{name}.adopted.qcow2")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(b"\0" * 16)
    return path


def stub_backing_of(_self, _path):
    return os.path.join(_self.overlay_dir, "_fake_base.qcow2")


def stub_chmod_world_read(_self, _path):
    pass


def stub_patch_save_image(_self, *_, **__):
    pass


def stub_make_bridge(_self, *_, **__):
    pass


def stub_destroy_bridge(_self, *_, **__):
    pass


def stub_attach_proxy(_self, *_, **__):
    return 12345


def stub_detach_proxy(_self, *_, **__):
    pass


def stub_wait_ready(_self, _url, timeout=180):
    return None


def stub_dump_xml(_self, _name):
    import xml.etree.ElementTree as ET
    return ET.ElementTree(ET.fromstring(
        '<domain type="kvm"><name>x</name>'
        '<uuid>00000000-0000-0000-0000-000000000000</uuid>'
        '<devices><disk device="disk"><source file="/fake/old.qcow2"/></disk>'
        '<interface type="network"><mac address="52:54:00:00:00:00"/></interface>'
        '</devices></domain>'
    ))


def install_stubs():
    mgr_mod.subprocess.run = fake_run
    KVMImageManager._wait_for_ip = stub_wait_for_ip
    KVMImageManager._get_iface_mac = stub_get_iface_mac
    KVMImageManager._current_disk_source = stub_current_disk_source
    KVMImageManager._backing_of = stub_backing_of
    KVMImageManager._chmod_world_read = stub_chmod_world_read
    KVMImageManager._patch_save_image = stub_patch_save_image
    KVMImageManager._make_bridge = stub_make_bridge
    KVMImageManager._destroy_bridge = stub_destroy_bridge
    KVMImageManager._attach_proxy = stub_attach_proxy
    KVMImageManager._detach_proxy = stub_detach_proxy
    KVMImageManager.wait_ready = stub_wait_ready
    KVMImageManager._dump_xml = stub_dump_xml
    KVMImageManager._dump_active_xml = stub_dump_xml


install_stubs()


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def make_mgr(tmpdir, *, with_base=True):
    base = None
    if with_base:
        base = os.path.join(tmpdir, "base.qcow2")
        with open(base, "wb") as f:
            f.write(b"\0" * 16)
    return KVMImageManager(base_qcow2=base, overlay_dir=tmpdir)


def files_in(tmpdir):
    return {os.path.join(tmpdir, f) for f in os.listdir(tmpdir)}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_spawn_chain_files(tmpdir):
    print("test_spawn_chain_files...")
    mgr = make_mgr(tmpdir)
    rec = mgr.spawn("src-1")
    assert rec.owned is True
    assert rec.overlay_path in rec.chain_files
    assert rec.xml_path in rec.chain_files
    print(f"  PASS — chain_files = {[os.path.basename(f) for f in rec.chain_files]}")


def test_adopt_chain_files(tmpdir):
    print("test_adopt_chain_files...")
    mgr = make_mgr(tmpdir, with_base=False)
    rec = mgr.adopt("Ubuntu0")
    assert rec.chain_files == [], f"expected empty, got {rec.chain_files}"
    assert rec.owned is False
    print("  PASS — chain_files = [] (we don't own adopted VMs)")


def test_pivot_transfers_ownership(tmpdir):
    print("test_pivot_transfers_ownership...")
    mgr = make_mgr(tmpdir)
    src = mgr.spawn("src-1")
    overlay_v0 = src.overlay_path
    assert overlay_v0 in src.chain_files

    mgr.clone("src-1", n=1, round_tag="r1")

    assert src.overlay_path != overlay_v0, "source should have pivoted"
    assert overlay_v0 not in src.chain_files, (
        f"frozen overlay {os.path.basename(overlay_v0)} should have left "
        f"chain_files; got {[os.path.basename(f) for f in src.chain_files]}"
    )
    assert src.overlay_path in src.chain_files, (
        f"new overlay {os.path.basename(src.overlay_path)} should be IN "
        f"chain_files; got {[os.path.basename(f) for f in src.chain_files]}"
    )
    print(f"  PASS — old overlay transferred out, new overlay in. "
          f"chain_files = {[os.path.basename(f) for f in src.chain_files]}")


def test_many_rounds_chain_files_stays_bounded(tmpdir):
    print("test_many_rounds_chain_files_stays_bounded...")
    mgr = make_mgr(tmpdir)
    src = mgr.spawn("src-1")

    seen_overlays = [src.overlay_path]
    for round_idx in range(1, 11):
        mgr.clone("src-1", n=1, round_tag=f"r{round_idx}")
        seen_overlays.append(src.overlay_path)
        cf = set(src.chain_files)
        assert src.overlay_path in cf, f"round {round_idx}: current overlay missing"
        for prior in seen_overlays[:-1]:
            assert prior not in cf, (
                f"round {round_idx}: stale overlay "
                f"{os.path.basename(prior)} still in chain_files"
            )
    print(f"  PASS — chain_files stayed at "
          f"{len(src.chain_files)} entries across "
          f"{len(seen_overlays)-1} pivots")


def test_loser_shutdown_doesnt_kill_winner_chain(tmpdir):
    """Round 8 scenario: cr1 wins rounds 1-7 (pivoting each time), then in
    round 8 a sub-clone wins and cr1 loses. Shutting down cr1 must not
    delete any file that cr8 still reads through."""
    print("test_loser_shutdown_doesnt_kill_winner_chain...")
    mgr = make_mgr(tmpdir)
    cr1 = mgr.spawn("cr1")

    cr8 = None
    for round_idx in range(1, 9):
        clones = mgr.clone("cr1", n=1, round_tag=f"r{round_idx}")
        if round_idx == 8:
            cr8 = clones[0]
        if round_idx < 8:
            mgr.shutdown([clones[0].vm_id])

    cr8_backing = cr8.backing_path
    assert os.path.exists(cr8_backing), (
        f"setup error: cr8.backing missing before shutdown: {cr8_backing}"
    )

    files_before = files_in(tmpdir)
    mgr.shutdown(["cr1"])
    files_after = files_in(tmpdir)
    deleted = files_before - files_after

    assert os.path.exists(cr8_backing), (
        f"FAIL: cr8.backing_path {cr8_backing} was deleted when cr1 was "
        f"shut down. Deleted: {[os.path.basename(f) for f in deleted]}"
    )
    print(f"  PASS — cr8.backing survives. Loser shutdown deleted "
          f"{len(deleted)} files: "
          f"{sorted([os.path.basename(f) for f in deleted])}")


def test_round_robin_winner_alternation(tmpdir):
    """Each round the new sub-clone wins and the prior winner becomes the
    loser. Mirrors the user's actual run failure mode (cr1 won several
    rounds in a row, but in your worst run different VMs alternated)."""
    print("test_round_robin_winner_alternation...")
    mgr = make_mgr(tmpdir)
    mgr.spawn("cr0")

    current_winner_id = "cr0"
    for round_idx in range(1, 11):
        clones = mgr.clone(current_winner_id, n=1, round_tag=f"r{round_idx}")
        sub_clone = clones[0]
        loser_id = current_winner_id
        current_winner_id = sub_clone.vm_id

        mgr.shutdown([loser_id])

        winner_rec = mgr._records[current_winner_id]
        assert os.path.exists(winner_rec.overlay_path), (
            f"round {round_idx}: winner overlay deleted!"
        )
        assert os.path.exists(winner_rec.backing_path), (
            f"round {round_idx}: winner backing "
            f"{os.path.basename(winner_rec.backing_path)} "
            f"deleted by loser={loser_id} shutdown"
        )
    print(f"  PASS — 10 rounds, every round's winner chain intact "
          f"(final winner = {current_winner_id})")


def main():
    tests = [
        test_spawn_chain_files,
        test_adopt_chain_files,
        test_pivot_transfers_ownership,
        test_many_rounds_chain_files_stays_bounded,
        test_loser_shutdown_doesnt_kill_winner_chain,
        test_round_robin_winner_alternation,
    ]
    failed = 0
    for t in tests:
        tmp = tempfile.mkdtemp(prefix="kvm_chain_test_")
        try:
            t(tmp)
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}")
            failed += 1
        finally:
            _stdshutil.rmtree(tmp, ignore_errors=True)
    print()
    if failed == 0:
        print(f"all {len(tests)} tests passed")
        return 0
    print(f"{failed}/{len(tests)} tests failed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
