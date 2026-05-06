"""KVM/libvirt image management for s3_parallel branch fan-out.

Pure libvirt/qcow2 operations. Knows nothing about VMInterface. The
companion adapter is `kvm_vm_interface.py`.

Cloning primitive (disk-only, cold-boot clones):
  1. virsh snapshot-create-as <src> r<round> \\
       --diskspec vda,file=<new_overlay>,snapshot=external \\
       --disk-only --atomic --no-metadata
     Source keeps running on `<new_overlay>`; the file it was using just
     before the snapshot is now frozen and shared as the backing file for
     all clones in this round.
  2. for each clone i:
       qemu-img create -f qcow2 -F qcow2 -b <frozen-disk> <clone-overlay>
       virsh define <clone-xml>; virsh start <clone-name>
       (clone cold-boots; we poll OSWorld API for readiness)

KNOWN LIMITATION — live (mid-execution) cloning is NOT implemented.
libvirt's `virsh restore` and `save-image-define` strictly validate that
a saved memory dump's name + UUID match the target XML. There is no
flag to bypass the check, so we cannot use libvirt's save+restore as a
fork primitive without either (a) hex-editing the savefile in place to
swap identity, or (b) bypassing libvirt and starting clones via raw
qemu-system with `-incoming "exec:..."`. Both are out of scope for this
prototype. The disk-only path here gives the orchestrator a working
clone primitive at the cost of a per-round Ubuntu boot (~30-60 s).
"""

from __future__ import annotations

import logging
import os
import random
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Records & helpers
# ---------------------------------------------------------------------------


@dataclass
class _VMRecord:
    vm_id: str  # libvirt domain name; primary key
    overlay_path: str
    backing_path: str  # the file <overlay_path> is backed by (frozen)
    xml_path: str
    ip: Optional[str] = None
    chain_files: List[str] = field(default_factory=list)
    """All overlay/memory files we own for this VM. Deleted on shutdown."""


def _gen_mac() -> str:
    octets = [
        0x52, 0x54, 0x00,
        random.randint(0x00, 0x7F),
        random.randint(0x00, 0xFF),
        random.randint(0x00, 0xFF),
    ]
    return ":".join(f"{b:02x}" for b in octets)


# ---------------------------------------------------------------------------
# KVMImageManager
# ---------------------------------------------------------------------------


class KVMImageManager:
    def __init__(
        self,
        base_qcow2: str,
        overlay_dir: str,
        libvirt_uri: str = "qemu:///system",
        source_template_domain: str = "Ubuntu0",
        ready_timeout: float = 180.0,
    ):
        self.base_qcow2 = os.path.abspath(base_qcow2)
        self.overlay_dir = os.path.abspath(overlay_dir)
        self.libvirt_uri = libvirt_uri
        self.source_template_domain = source_template_domain
        self.ready_timeout = ready_timeout
        os.makedirs(self.overlay_dir, exist_ok=True)
        if not os.path.exists(self.base_qcow2):
            raise FileNotFoundError(f"base qcow2 not found: {self.base_qcow2}")
        self._records: Dict[str, _VMRecord] = {}

    # -- subprocess wrappers -------------------------------------------------

    def _virsh(self, *args, check: bool = True) -> subprocess.CompletedProcess:
        cmd = ["virsh", "-c", self.libvirt_uri, *args]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if check and result.returncode != 0:
            raise RuntimeError(
                f"virsh {' '.join(args)} failed (rc={result.returncode}): {result.stderr.strip()}"
            )
        return result

    @staticmethod
    def _qemu_img_create(base: str, overlay: str) -> None:
        cmd = ["qemu-img", "create", "-f", "qcow2", "-F", "qcow2", "-b", base, overlay]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(f"qemu-img create failed: {result.stderr.strip()}")

    # -- domain XML manipulation --------------------------------------------

    def _dump_xml(self, name: str) -> ET.ElementTree:
        result = self._virsh("dumpxml", "--inactive", name)
        return ET.ElementTree(ET.fromstring(result.stdout))

    def _dump_active_xml(self, name: str) -> ET.ElementTree:
        # Active domain XML — used to inspect current disk source mid-run.
        result = self._virsh("dumpxml", name)
        return ET.ElementTree(ET.fromstring(result.stdout))

    @staticmethod
    def _rewrite_for_clone(
        tree: ET.ElementTree,
        new_name: str,
        overlay_path: str,
        backing_path: str,
        regenerate_uuid: bool,
    ) -> None:
        """Rewrite a domain XML for either a fresh spawn or a live-restore clone.

        For fresh spawns (`regenerate_uuid=True`), pick a brand-new UUID so the
        domain doesn't collide with the source template's persistent definition.
        For live-restore clones (`regenerate_uuid=False`), KEEP the source's
        UUID — libvirt's `restore` / `save-image-define` validates that the new
        XML's UUID matches the saved state's, so the clone must inherit it.
        Two transient domains with the same UUID is a documented quirk of the
        live-clone-via-restore pattern.
        """
        root = tree.getroot()
        if "id" in root.attrib:
            del root.attrib["id"]

        name_el = root.find("name")
        if name_el is None:
            name_el = ET.SubElement(root, "name")
        name_el.text = new_name

        if regenerate_uuid:
            uuid_el = root.find("uuid")
            if uuid_el is None:
                uuid_el = ET.SubElement(root, "uuid")
            uuid_el.text = str(uuid.uuid4())

        # Drop seclabel blocks so libvirt regenerates them per-VM.
        for sec in root.findall("seclabel"):
            root.remove(sec)

        devices = root.find("devices")
        if devices is None:
            raise ValueError("source XML has no <devices>")

        disk = next(
            (d for d in devices.findall("disk") if d.get("device") == "disk"), None
        )
        if disk is None:
            raise ValueError("source XML has no <disk device='disk'>")

        source_el = disk.find("source")
        if source_el is None:
            source_el = ET.SubElement(disk, "source")
        source_el.set("file", overlay_path)
        source_el.attrib.pop("index", None)

        for bs in disk.findall("backingStore"):
            disk.remove(bs)
        bs = ET.SubElement(disk, "backingStore", {"type": "file"})
        ET.SubElement(bs, "format", {"type": "qcow2"})
        ET.SubElement(bs, "source", {"file": backing_path})
        ET.SubElement(bs, "backingStore")

        # Strip runtime-assigned alias/address from each device.
        for dev in list(devices):
            for alias in dev.findall("alias"):
                dev.remove(alias)
            for addr in dev.findall("address"):
                dev.remove(addr)

        # Fresh MAC.
        iface = devices.find("interface")
        if iface is not None:
            mac = iface.find("mac")
            if mac is None:
                mac = ET.SubElement(iface, "mac")
            mac.set("address", _gen_mac())

    # -- public API ---------------------------------------------------------

    def spawn(self, name: str) -> _VMRecord:
        """Boot a fresh VM cloned from the immutable base. Source for round 0."""
        overlay = os.path.join(self.overlay_dir, f"{name}.qcow2")
        xml_path = os.path.join(self.overlay_dir, f"{name}.xml")
        self._qemu_img_create(self.base_qcow2, overlay)

        tree = self._dump_xml(self.source_template_domain)
        self._rewrite_for_clone(
            tree, name, overlay, self.base_qcow2, regenerate_uuid=True
        )
        tree.write(xml_path, encoding="unicode")

        self._virsh("define", xml_path)
        self._virsh("start", name)

        ip = self._wait_for_ip(name)
        self.wait_ready(ip)

        rec = _VMRecord(
            vm_id=name,
            overlay_path=overlay,
            backing_path=self.base_qcow2,
            xml_path=xml_path,
            ip=ip,
            chain_files=[overlay, xml_path],
        )
        self._records[name] = rec
        logger.info("spawned VM %s at %s (overlay=%s)", name, ip, overlay)
        return rec

    def clone(self, source_id: str, n: int, round_tag: str) -> List[_VMRecord]:
        """Disk-only atomic snapshot + N cold-boot clones.

        See module docstring for why memory restore is not used.
        """
        if source_id not in self._records:
            raise KeyError(f"unknown source vm_id: {source_id}")
        if n < 1:
            return []

        source_rec = self._records[source_id]

        # File the source is currently writing to — will become the *backing*
        # for clones once we pivot.
        frozen_disk = self._current_disk_source(source_id)

        # The new overlay the source will pivot to.
        new_source_overlay = os.path.join(
            self.overlay_dir, f"{source_id}.{round_tag}.qcow2"
        )
        snapshot_name = f"{round_tag}-{uuid.uuid4().hex[:6]}"
        self._virsh(
            "snapshot-create-as",
            source_id,
            snapshot_name,
            "--diskspec",
            f"vda,file={new_source_overlay},snapshot=external",
            "--disk-only",
            "--atomic",
            "--no-metadata",
        )
        source_rec.chain_files.append(new_source_overlay)
        source_rec.overlay_path = new_source_overlay
        source_rec.backing_path = frozen_disk

        clones: List[_VMRecord] = []
        source_xml_tree = self._dump_active_xml(source_id)
        for i in range(n):
            clone_name = f"{source_id}-c{round_tag}-{i}-{uuid.uuid4().hex[:4]}"
            clone_overlay = os.path.join(self.overlay_dir, f"{clone_name}.qcow2")
            clone_xml_path = os.path.join(self.overlay_dir, f"{clone_name}.xml")
            self._qemu_img_create(frozen_disk, clone_overlay)

            tree = ET.ElementTree(
                ET.fromstring(ET.tostring(source_xml_tree.getroot()))
            )
            # Cold-boot path: full identity rewrite (new name + new UUID).
            self._rewrite_for_clone(
                tree,
                clone_name,
                clone_overlay,
                frozen_disk,
                regenerate_uuid=True,
            )
            tree.write(clone_xml_path, encoding="unicode")

            self._virsh("define", clone_xml_path)
            self._virsh("start", clone_name)
            ip = self._wait_for_ip(clone_name)
            self.wait_ready(ip)

            rec = _VMRecord(
                vm_id=clone_name,
                overlay_path=clone_overlay,
                backing_path=frozen_disk,
                xml_path=clone_xml_path,
                ip=ip,
                chain_files=[clone_overlay, clone_xml_path],
            )
            self._records[clone_name] = rec
            clones.append(rec)
            logger.info(
                "cold-boot cloned %s -> %s at %s (overlay=%s, backing=%s)",
                source_id,
                clone_name,
                ip,
                clone_overlay,
                frozen_disk,
            )

        return clones

    def shutdown(self, vm_ids: List[str]) -> None:
        for vm_id in vm_ids:
            rec = self._records.pop(vm_id, None)
            try:
                self._virsh("destroy", vm_id, check=False)
                self._virsh("undefine", vm_id, check=False)
            except Exception as e:
                logger.warning("shutdown of %s: virsh raised %s", vm_id, e)

            if rec is None:
                continue
            for path in rec.chain_files:
                try:
                    if os.path.exists(path):
                        os.unlink(path)
                except OSError as e:
                    logger.warning("could not delete %s: %s", path, e)
            logger.info("shut down VM %s", vm_id)

    def get_ip(self, vm_id: str) -> str:
        rec = self._records.get(vm_id)
        if rec is None or rec.ip is None:
            ip = self._wait_for_ip(vm_id)
            if rec is not None:
                rec.ip = ip
            return ip
        return rec.ip

    # -- internals ----------------------------------------------------------

    def _current_disk_source(self, name: str) -> str:
        result = self._virsh("domblklist", name, "--details")
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[2] == "vda":
                return parts[3]
        raise RuntimeError(f"could not find vda disk source for {name}")

    def _wait_for_ip(self, name: str, timeout: float = 60.0) -> str:
        deadline = time.time() + timeout
        while time.time() < deadline:
            result = self._virsh("domifaddr", name, check=False)
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    for tok in line.split():
                        if "/" in tok and tok.split("/")[0].count(".") == 3:
                            return tok.split("/")[0]
            time.sleep(2)
        raise TimeoutError(f"timed out waiting for IP of {name}")

    def wait_ready(self, ip: str, timeout: Optional[float] = None) -> None:
        timeout = timeout if timeout is not None else self.ready_timeout
        deadline = time.time() + timeout
        url = f"http://{ip}:5000/platform"
        while time.time() < deadline:
            try:
                r = requests.get(url, timeout=5)
                if r.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(2)
        raise TimeoutError(f"OSWorld API at {url} not ready within {timeout}s")
