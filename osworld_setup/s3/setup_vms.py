"""
Pre-run setup: clone a base VMware VM N times so that run_parallel.py has
N independent VMs to work with.

Run this ONCE before starting any experiment. Each clone:
  1. Is a full directory copy of the base VM (new UUID, MAC address, VMCI ID).
  2. Gets its own 'init_state' snapshot (required by OSWorld's env.reset()).
  3. Is left stopped — ready to be picked up by run_parallel.py.

Usage (from Agent-S/osworld_setup/s3/, or any dir — uses absolute paths):

    python setup_vms.py \\
        --base_vm /path/to/vmware_vm_data/Ubuntu/Ubuntu.vmx \\
        --num_vms 10 \\
        --vms_dir /path/to/vmware_vm_data

The script prints the list of VMX paths at the end — copy them into
run_parallel.py's --vm_paths argument.
"""

import argparse
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import time

import requests

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s %(levelname)s] %(message)s",
)
logger = logging.getLogger("setup_vms")

# Allow importing from OSWorld when run from any directory
_osworld = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../OSWorld"))
if os.path.isdir(_osworld):
    sys.path.insert(0, _osworld)

from desktop_env.providers.vmware.manager import _update_vm


# ---------------------------------------------------------------------------
# VMware helpers
# ---------------------------------------------------------------------------

def _vmrun_type():
    if platform.system() in ("Windows", "Linux"):
        return ["-T", "ws"]
    elif platform.system() == "Darwin":
        return ["-T", "fusion"]
    raise RuntimeError("Unsupported OS")


def vmrun(*parts, check=True, timeout=120):
    cmd = ["vmrun"] + _vmrun_type() + [str(p) for p in parts]
    logger.debug(f"$ {' '.join(cmd)}")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        if check:
            raise RuntimeError(
                f"vmrun timed out after {timeout}s: {' '.join(cmd)}"
            )
        return 124, "", f"timed out after {timeout}s"

    if check and r.returncode != 0:
        raise RuntimeError(f"vmrun failed: {r.stderr.strip()}")
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def list_running_vms() -> list:
    # Short timeout: vmrun list should return quickly; don't let a slow call
    # eat into the polling budget of callers like start_vm.
    _, out, _ = vmrun("list", check=False, timeout=30)
    lines = out.splitlines()
    # First line is "Total running VMs: N"
    return [l.strip() for l in lines[1:] if l.strip()]


def start_vm(vmx: str, headless: bool = True):
    target = os.path.abspath(os.path.normpath(vmx))
    args = ["nogui"] if headless else []

    # Fire-and-forget: vmrun start blocks on some Linux systems until the VM
    # finishes booting (3-5+ min).  Using subprocess.run with timeout=120 means
    # we kill vmrun after 2 min, then have very little of the 300s poll window
    # left.  Instead, launch it in the background and rely purely on vmrun list
    # to know when the VM is up.
    running_now = {os.path.abspath(os.path.normpath(p)) for p in list_running_vms()}
    if target not in running_now:
        cmd = ["vmrun"] + _vmrun_type() + ["start", vmx] + args
        logger.debug(f"$ {' '.join(cmd)} (background)")
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    deadline = time.time() + 300
    while time.time() < deadline:
        running = {
            os.path.abspath(os.path.normpath(p))
            for p in list_running_vms()
        }
        if target in running:
            return
        time.sleep(5)

    raise TimeoutError(f"VM did not appear in running list within 300s: {vmx}")


def stop_vm(vmx: str):
    rc, _, err = vmrun("stop", vmx, "soft", check=False, timeout=45)
    if rc != 0:
        logger.warning(f"Soft stop failed for {vmx}: {err}. Falling back to hard stop.")
        vmrun("stop", vmx, "hard", check=False, timeout=30)


def list_snapshots(vmx: str) -> list:
    _, out, _ = vmrun("listSnapshots", vmx, check=False, timeout=45)
    return [l.strip() for l in out.splitlines() if l.strip() and not l.startswith("Total")]


def create_snapshot(vmx: str, name: str):
    # Snapshot can take a long time on large VMs or slow storage.
    # Without libaio installed, VMware falls back to sync I/O and can take 20+ min.
    vmrun("snapshot", vmx, name, timeout=1800)


def get_guest_ip(vmx: str, timeout: int = 300) -> str:
    # Raise outer timeout from 120s → 300s: after a fresh boot the guest
    # networking stack can take 2-3 min to come up.  Use the non-blocking form
    # (no -wait flag) so each vmrun call returns quickly on failure instead of
    # blocking for up to 20s internally.
    deadline = time.time() + timeout
    ipv4_re = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
    while time.time() < deadline:
        rc, ip, err = vmrun(
            "getGuestIPAddress", vmx, check=False, timeout=10
        )
        ip = (ip or "").strip()
        # In some headless startup states vmrun can emit VMware Tools errors on
        # stdout; only accept valid IPv4 output as a guest IP.
        if rc == 0 and ip and ipv4_re.match(ip):
            return ip
        if ip:
            logger.debug(f"getGuestIPAddress returned non-IP output for {vmx}: {ip}")
        if err:
            logger.debug(f"getGuestIPAddress stderr for {vmx}: {err.strip()}")
        time.sleep(5)
    raise TimeoutError(f"Could not get IP for {vmx} within {timeout}s")


def wait_for_http(ip: str, port: int = 5000, timeout: int = 180):
    """Wait until the OSWorld guest HTTP server responds."""
    url = f"http://{ip}:{port}/screenshot"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError(f"HTTP server at {url} not ready within {timeout}s")


# ---------------------------------------------------------------------------
# Clone logic
# ---------------------------------------------------------------------------

def clone_vm(source_vmx: str, vm_name: str, vms_dir: str) -> str:
    """
    Copy source VM directory → vms_dir/vm_name/, then update UUID/MAC.
    Returns the path to the new VMX file.
    """
    source_dir = os.path.dirname(os.path.abspath(source_vmx))
    source_vmx_name = os.path.basename(source_vmx)       # e.g. "Ubuntu.vmx"
    dest_dir = os.path.join(vms_dir, vm_name)

    if os.path.exists(dest_dir):
        logger.info(f"  Directory already exists, skipping copy: {dest_dir}")
    else:
        logger.info(f"  Copying {source_dir} → {dest_dir}")
        shutil.copytree(source_dir, dest_dir)

    # Remove stale lock files that would prevent the VM from starting
    for entry in os.listdir(dest_dir):
        if entry.endswith(".lck"):
            shutil.rmtree(os.path.join(dest_dir, entry), ignore_errors=True)
            logger.info(f"  Removed lock: {entry}")

    # Update UUID, MAC, VMCI ID, display name — _update_vm also renames the
    # .vmx/.nvram/.vmsd/.vmxf files and the directory itself to vm_name.
    copied_vmx = os.path.join(dest_dir, source_vmx_name)
    if not os.path.exists(copied_vmx):
        # Already renamed from a previous run
        copied_vmx = os.path.join(dest_dir, f"{vm_name}.vmx")

    if os.path.exists(copied_vmx) and os.path.basename(copied_vmx) != f"{vm_name}.vmx":
        logger.info(f"  Updating VMX identifiers for {vm_name}")
        _update_vm(copied_vmx, vm_name)

    # After _update_vm the directory is renamed to vm_name (no-op if already named)
    final_vmx = os.path.join(vms_dir, vm_name, f"{vm_name}.vmx")
    if not os.path.exists(final_vmx):
        raise FileNotFoundError(f"Expected VMX not found after clone: {final_vmx}")

    return final_vmx


def setup_single_vm(source_vmx: str, vm_name: str, vms_dir: str, headless: bool) -> str:
    """Clone, boot, snapshot, stop. Returns final VMX path."""
    logger.info(f"\n--- Setting up {vm_name} ---")

    vmx = clone_vm(source_vmx, vm_name, vms_dir)
    logger.info(f"  VMX: {vmx}")

    # Check if init_state snapshot already exists (e.g., rerun after partial setup)
    snaps = list_snapshots(vmx)
    if "init_state" in snaps:
        logger.info(f"  'init_state' snapshot already present — skipping boot/snapshot step.")
        stop_vm(vmx)  # Ensure it's stopped for clean revert
        return vmx

    logger.info(f"  Starting VM (headless={headless})...")
    start_vm(vmx, headless=headless)

    logger.info("  Waiting for guest IP...")
    ip = get_guest_ip(vmx)
    logger.info(f"  Guest IP: {ip}")

    logger.info("  Waiting for OSWorld HTTP server...")
    wait_for_http(ip)
    logger.info("  VM is ready.")

    logger.info("  Creating 'init_state' snapshot...")
    create_snapshot(vmx, "init_state")
    logger.info("  Snapshot created.")

    logger.info("  Stopping VM...")
    stop_vm(vmx)
    logger.info("  Stopped.")

    return vmx


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Clone a base VMware VM N times for parallel OSWorld runs.")
    p.add_argument("--base_vm", required=True, help="Path to the source VMX (base image).")
    p.add_argument("--num_vms", type=int, default=10, help="Number of clones to create.")
    p.add_argument("--vms_dir", default="./vmware_vm_data", help="Directory to store VM clones.")
    p.add_argument("--start_index", type=int, default=0, help="Start numbering from this index (Ubuntu<N>).")
    p.add_argument("--headless", action="store_true", default=True, help="Boot VMs headless (default: True).")
    p.add_argument("--no_headless", dest="headless", action="store_false", help="Boot VMs with GUI.")
    args = p.parse_args()

    source_vmx = os.path.abspath(args.base_vm)
    if not os.path.exists(source_vmx):
        logger.error(f"Base VMX not found: {source_vmx}")
        sys.exit(1)

    vms_dir = os.path.abspath(args.vms_dir)
    os.makedirs(vms_dir, exist_ok=True)

    logger.info(f"Base VM : {source_vmx}")
    logger.info(f"VMs dir : {vms_dir}")
    logger.info(f"Clones  : {args.num_vms} (Ubuntu{args.start_index} … Ubuntu{args.start_index + args.num_vms - 1})")

    created = []
    failed = []

    for i in range(args.start_index, args.start_index + args.num_vms):
        vm_name = f"Ubuntu{i}"
        try:
            vmx = setup_single_vm(source_vmx, vm_name, vms_dir, args.headless)
            created.append(vmx)
        except Exception as e:
            logger.error(f"Failed to set up {vm_name}: {e}", exc_info=True)
            failed.append(vm_name)

    logger.info(f"\n{'='*60}")
    logger.info(f"Done: {len(created)} created, {len(failed)} failed")

    if created:
        vm_paths_str = ",".join(created)
        logger.info("\nVM paths for --vm_paths:\n")
        logger.info(f"  {vm_paths_str}\n")
        logger.info("Example run_parallel.py invocation:")
        logger.info(
            f"  python run_parallel.py \\\n"
            f"    --vm_paths {vm_paths_str} \\\n"
            f"    --result_dir_prefix ./results \\\n"
            f"    --test_all_meta_path evaluation_examples/test_nogdrive.json \\\n"
            f"    --model <MODEL> --model_provider <PROVIDER> \\\n"
            f"    --ground_provider <PROVIDER> --ground_url <URL> --ground_model <MODEL> \\\n"
            f"    --grounding_width 1920 --grounding_height 1080"
        )

    if failed:
        logger.warning(f"Failed VMs: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
