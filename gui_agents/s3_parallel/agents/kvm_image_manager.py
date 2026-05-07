"""KVM/libvirt image management for s3_parallel branch fan-out.

Pure libvirt/qcow2 + Linux-bridge operations. Knows nothing about
VMInterface; the companion adapter is `kvm_vm_interface.py`.

Cloning primitive — live-clone (mid-execution memory + disk):
  1. virsh snapshot-create-as <src> snap-<round> \\
       --diskspec vda,file=<new_overlay>,snapshot=external \\
       --memspec  file=<src_mem>,snapshot=external \\
       --atomic --no-metadata
     Source pivots onto <new_overlay> and keeps running. The file the
     source had pivoted onto BEFORE this snapshot is now frozen and
     becomes the read-only backing for clones in this round.
  2. for each clone i:
       - allocate per-clone bridge name, host-side IP, host port
       - qemu-img create overlay backed by frozen-disk
       - copy <src_mem> -> <clone_mem>; binary-patch the embedded XML
         (new name, new uuid, new disk source, new bridge)
       - bring up Linux bridge (no DHCP; /32 host IP; rp_filter=loose)
       - virsh restore <clone_mem> --running   (clone wakes alongside src)
       - install static ARP for src guest IP -> guest MAC on the bridge
       - spawn kvm_proxy on 127.0.0.1:<host_port> bound to the bridge
       - poll http://127.0.0.1:<host_port>/platform until ready
     Clone resumes mid-execution from the frozen memory state — no boot.

The binary-patch trick is documented in §9.4 of `2026-05-06-kvm-integration.md`
and verified end-to-end by `scripts/spike_test_per_clone_bridge.sh`. The
non-obvious gotchas (clone wakes at source's IP/MAC; backingStore must be
fully stripped to avoid apparmor mismatch; mem-dump file mode/ownership)
are handled below.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import shutil
import socket
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import requests

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_HEADER_SIZE = 92
_SAVE_MAGIC = b"LibvirtQemudSave"

# Range we allocate per-clone host-side bridge IPs from. Picked above
# virbr0's default DHCP pool — production hosts SHOULD shrink dnsmasq's
# pool to e.g. .2-.200 (see plan §9.4 gotcha #3) so this range is safe.
_HOST_IP_RANGE_START = 201
_HOST_IP_RANGE_END = 230  # inclusive
_HOST_IP_PREFIX = "192.168.122"

# Range we allocate proxy host ports from. Default to a band that doesn't
# overlap with podman/conmon (15000-19999) or common dev ports.
_HOST_PORT_RANGE_START = 28001
_HOST_PORT_RANGE_END = 28999


# ---------------------------------------------------------------------------
# Records & helpers
# ---------------------------------------------------------------------------


@dataclass
class _VMRecord:
    """Internal bookkeeping for one VM owned by KVMImageManager.

    For the SOURCE (round-0 spawn): `ip` / `port` are the guest's real
    address (192.168.122.x:5000) and `bridge`/`host_bridge_ip`/proxy
    fields are None. Source talks via libvirt's default virbr0.

    For a CLONE (live-restore): `ip` is "127.0.0.1" and `port` is the
    host-allocated proxy port. The clone's *in-guest* identity stays at
    the source's `guest_ip`/`guest_mac` (frozen into the migration
    stream) — we route around the collision via the per-clone bridge.
    """

    vm_id: str  # libvirt domain name; primary key
    role: str   # "source" or "clone"
    overlay_path: str
    backing_path: str
    xml_path: Optional[str]

    # Endpoint reachable from host:
    ip: str
    port: int

    # In-guest identity (clone inherits source's because it resumes from src memory):
    guest_ip: str
    guest_mac: str

    # Clone-only:
    bridge: Optional[str] = None
    host_bridge_ip: Optional[str] = None
    mem_file: Optional[str] = None
    proxy_pid: Optional[int] = None
    proxy_pid_file: Optional[str] = None
    proxy_log: Optional[str] = None

    # Files EXCLUSIVELY owned by this VM right now — safe to delete on
    # shutdown without affecting any other live VM. Includes the current
    # active overlay (writable top of the qcow2 chain) plus auxiliary
    # files (mem dump, xml, proxy log/pid). Frozen ancestor files are
    # NOT in this list — once a pivot happens, the previously-active
    # overlay is shared with sub-clones and gets removed from this list.
    # Result: shutdown can blindly delete `chain_files` with no
    # cross-VM checks. Trade-off: leaked frozen files when an entire
    # descendant chain dies; cleaned up by periodic blockcommit.
    chain_files: List[str] = field(default_factory=list)

    # True when the manager created the libvirt domain itself (spawn/clone)
    # and is therefore allowed to destroy + undefine + delete files on
    # shutdown. False for adopt()-registered domains we don't own.
    owned: bool = True


def _gen_mac() -> str:
    octets = [
        0x52, 0x54, 0x00,
        random.randint(0x00, 0x7F),
        random.randint(0x00, 0xFF),
        random.randint(0x00, 0xFF),
    ]
    return ":".join(f"{b:02x}" for b in octets)


def _bridge_name(clone_name: str) -> str:
    """Hash the clone name into a 12-char bridge name (15-char IFNAMSIZ limit)."""
    h = hashlib.md5(clone_name.encode()).hexdigest()[:8]
    return f"vbr-{h}"


# ---------------------------------------------------------------------------
# KVMImageManager
# ---------------------------------------------------------------------------


class KVMImageManager:
    def __init__(
        self,
        base_qcow2: Optional[str],
        overlay_dir: str,
        libvirt_uri: str = "qemu:///system",
        source_template_domain: str = "Ubuntu0",
        ready_timeout: float = 180.0,
        host_ip_range: Optional[range] = None,
        host_port_range: Optional[range] = None,
    ):
        # base_qcow2 is only required by `spawn()`; `adopt()` works without
        # one. Validate lazily so callers that only adopt existing domains
        # don't need to point at a real base image.
        self.base_qcow2 = os.path.abspath(base_qcow2) if base_qcow2 else None
        self.overlay_dir = os.path.abspath(overlay_dir)
        self.libvirt_uri = libvirt_uri
        self.source_template_domain = source_template_domain
        self.ready_timeout = ready_timeout
        os.makedirs(self.overlay_dir, exist_ok=True)
        self._records: Dict[str, _VMRecord] = {}
        self._used_host_ips: Set[str] = set()
        self._used_host_ports: Set[int] = set()
        self._host_ip_range = host_ip_range or range(
            _HOST_IP_RANGE_START, _HOST_IP_RANGE_END + 1
        )
        self._host_port_range = host_port_range or range(
            _HOST_PORT_RANGE_START, _HOST_PORT_RANGE_END + 1
        )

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

    @staticmethod
    def _run(cmd, check: bool = True) -> subprocess.CompletedProcess:
        result = subprocess.run(cmd, text=True, capture_output=True)
        if check and result.returncode != 0:
            raise RuntimeError(
                f"cmd failed (rc={result.returncode}): {' '.join(cmd)}: {result.stderr.strip()}"
            )
        return result

    # -- domain XML manipulation --------------------------------------------

    def _dump_xml(self, name: str) -> ET.ElementTree:
        result = self._virsh("dumpxml", "--inactive", name)
        return ET.ElementTree(ET.fromstring(result.stdout))

    def _dump_active_xml(self, name: str) -> ET.ElementTree:
        result = self._virsh("dumpxml", name)
        return ET.ElementTree(ET.fromstring(result.stdout))

    def _get_iface_mac(self, name: str) -> str:
        tree = self._dump_active_xml(name)
        iface = tree.getroot().find(".//interface")
        if iface is None:
            raise RuntimeError(f"no <interface> in {name} xml")
        mac = iface.find("mac")
        if mac is None or not mac.get("address"):
            raise RuntimeError(f"no MAC in {name} xml")
        return mac.get("address")

    @staticmethod
    def _rewrite_for_spawn(
        tree: ET.ElementTree,
        new_name: str,
        overlay_path: str,
        backing_path: str,
    ) -> None:
        """Rewrite a domain XML for a fresh spawn (round-0 source).

        Picks a brand-new UUID + MAC and points the disk at the freshly
        created overlay. Used only by `spawn()`; clones use the binary
        save-image patch instead (which keeps the saved-state UUID intact).
        """
        root = tree.getroot()
        if "id" in root.attrib:
            del root.attrib["id"]

        name_el = root.find("name")
        if name_el is None:
            name_el = ET.SubElement(root, "name")
        name_el.text = new_name

        uuid_el = root.find("uuid")
        if uuid_el is None:
            uuid_el = ET.SubElement(root, "uuid")
        uuid_el.text = str(uuid.uuid4())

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

        # Strip ALL <backingStore> elements; libvirt will rewalk the qcow2
        # chain at start time and grant apparmor coverage to every file.
        # See plan §9.4 gotcha #2.
        for bs in list(disk.findall("backingStore")):
            disk.remove(bs)

        for dev in list(devices):
            for alias in dev.findall("alias"):
                dev.remove(alias)
            for addr in dev.findall("address"):
                dev.remove(addr)

        iface = devices.find("interface")
        if iface is not None:
            mac = iface.find("mac")
            if mac is None:
                mac = ET.SubElement(iface, "mac")
            mac.set("address", _gen_mac())

    # -- public API ---------------------------------------------------------

    def spawn(self, name: str) -> _VMRecord:
        """Boot a fresh VM cloned from the immutable base. Round-0 source."""
        if not self.base_qcow2 or not os.path.exists(self.base_qcow2):
            raise FileNotFoundError(
                f"spawn() requires a valid base qcow2; got {self.base_qcow2!r}"
            )
        overlay = os.path.join(self.overlay_dir, f"{name}.qcow2")
        xml_path = os.path.join(self.overlay_dir, f"{name}.xml")
        self._qemu_img_create(self.base_qcow2, overlay)

        tree = self._dump_xml(self.source_template_domain)
        self._rewrite_for_spawn(tree, name, overlay, self.base_qcow2)
        tree.write(xml_path, encoding="unicode")

        self._virsh("define", xml_path)
        self._virsh("start", name)

        ip = self._wait_for_ip(name)
        self.wait_ready(f"http://{ip}:5000/platform")
        mac = self._get_iface_mac(name)

        rec = _VMRecord(
            vm_id=name,
            role="source",
            overlay_path=overlay,
            backing_path=self.base_qcow2,
            xml_path=xml_path,
            ip=ip,
            port=5000,
            guest_ip=ip,
            guest_mac=mac,
            chain_files=[overlay, xml_path],
        )
        self._records[name] = rec
        logger.info("spawned VM %s at %s mac=%s overlay=%s", name, ip, mac, overlay)
        return rec

    def adopt(self, name: str) -> _VMRecord:
        """Register an already-running libvirt domain as a source VM.

        Useful when the orchestrator wants to use a hand-managed VM (e.g.
        Ubuntu0 from `virsh list`) as the round-0 source instead of going
        through `spawn()`. Inspects the running domain to fill in the
        record; the manager will NOT delete its disk on shutdown (we
        didn't create it).
        """
        ip = self._wait_for_ip(name, timeout=10)
        mac = self._get_iface_mac(name)
        overlay_path = self._current_disk_source(name)
        rec = _VMRecord(
            vm_id=name,
            role="source",
            overlay_path=overlay_path,
            backing_path=self._backing_of(overlay_path) or self.base_qcow2 or "",
            xml_path=None,
            ip=ip,
            port=5000,
            guest_ip=ip,
            guest_mac=mac,
            chain_files=[],  # we don't own the disk; caller manages it
            owned=False,
        )
        self._records[name] = rec
        logger.info("adopted existing VM %s at %s mac=%s", name, ip, mac)
        return rec

    def clone(self, source_id: str, n: int, round_tag: str) -> List[_VMRecord]:
        """Live-clone the source N times via disk+memory snapshot + binary patch.

        Source keeps running throughout. Each clone resumes mid-execution
        from the snapshot's memory state, isolated on its own per-clone
        Linux bridge.
        """
        if source_id not in self._records:
            raise KeyError(f"unknown source vm_id: {source_id}")
        if n < 1:
            return []

        src = self._records[source_id]
        # role is informational only — any registered running domain (source
        # or a clone from a previous round) can be snapshotted. The
        # orchestrator promotes the round-k winner clone to round-(k+1)
        # source by passing its vm_id here. Verified at depth 2 by the spike.

        round_id = f"{round_tag}-{uuid.uuid4().hex[:6]}"
        new_src_overlay = os.path.join(
            self.overlay_dir, f"{source_id}.{round_id}.qcow2"
        )
        src_mem_dump = os.path.join(self.overlay_dir, f"{source_id}.{round_id}.mem")
        snapshot_name = f"snap-{round_id}"

        # --- 1. atomic disk + memory snapshot --------------------------------
        self._virsh(
            "snapshot-create-as",
            source_id,
            snapshot_name,
            "--diskspec", f"vda,file={new_src_overlay},snapshot=external",
            "--memspec",  f"file={src_mem_dump},snapshot=external",
            "--atomic",
            "--no-metadata",
        )
        # Make the dump readable by this process (libvirt may write it 0600 root:root).
        self._chmod_world_read(src_mem_dump)

        # The disk source had been writing to `src.overlay_path` until the
        # snapshot pivoted it onto `new_src_overlay`. The previous file is
        # now frozen and will back all clones in this round, so it
        # transitions from "exclusive to src" to "shared" — drop it from
        # src.chain_files and add the new exclusive overlay in its place.
        # If src never had `frozen_disk` listed (eg adopted Ubuntu0 with
        # an empty chain_files), `remove` is a no-op via try/except.
        frozen_disk = src.overlay_path
        src.overlay_path = new_src_overlay
        src.backing_path = frozen_disk
        try:
            src.chain_files.remove(frozen_disk)
        except ValueError:
            pass
        src.chain_files.append(new_src_overlay)

        clones: List[_VMRecord] = []
        try:
            for i in range(n):
                clones.append(
                    self._materialise_clone(
                        src=src,
                        i=i,
                        round_id=round_id,
                        frozen_disk=frozen_disk,
                        src_mem_dump=src_mem_dump,
                    )
                )
        finally:
            # Canonical mem dump is only needed long enough to copy+patch
            # per-clone copies; remove it to free RAM-backed FS space.
            if os.path.exists(src_mem_dump):
                try:
                    os.unlink(src_mem_dump)
                except OSError as e:
                    logger.warning("could not delete %s: %s", src_mem_dump, e)

        return clones

    def _materialise_clone(
        self,
        src: _VMRecord,
        i: int,
        round_id: str,
        frozen_disk: str,
        src_mem_dump: str,
    ) -> _VMRecord:
        clone_name = f"{src.vm_id}-c{round_id}-{i}-{uuid.uuid4().hex[:4]}"
        clone_overlay = os.path.join(self.overlay_dir, f"{clone_name}.qcow2")
        clone_mem = os.path.join(self.overlay_dir, f"{clone_name}.mem")
        bridge = _bridge_name(clone_name)
        host_bridge_ip = self._alloc_host_ip()
        host_port = self._alloc_host_port()
        proxy_pid_file = os.path.join(self.overlay_dir, f"{clone_name}.proxy.pid")
        proxy_log = os.path.join(self.overlay_dir, f"{clone_name}.proxy.log")

        # 1) per-clone overlay backed by the frozen source disk.
        self._qemu_img_create(frozen_disk, clone_overlay)

        # 2) per-clone memory dump with patched identity.
        shutil.copyfile(src_mem_dump, clone_mem)
        self._chmod_world_read(clone_mem)
        new_uuid = str(uuid.uuid4())
        self._patch_save_image(
            clone_mem,
            new_name=clone_name,
            new_uuid=new_uuid,
            new_disk=clone_overlay,
            new_bridge=bridge,
        )

        # 3) per-clone Linux bridge (no DHCP, /32 host IP, rp_filter=loose).
        self._make_bridge(bridge, host_bridge_ip)

        # 4) restore the clone alongside the source.
        try:
            self._virsh("restore", clone_mem, "--running")
        except Exception:
            self._destroy_bridge(bridge)
            self._used_host_ips.discard(host_bridge_ip)
            self._used_host_ports.discard(host_port)
            raise

        # 5) static ARP + bridge-bound proxy daemon.
        proxy_pid = self._attach_proxy(
            clone_name=clone_name,
            bridge=bridge,
            host_port=host_port,
            guest_ip=src.guest_ip,
            guest_mac=src.guest_mac,
            pid_file=proxy_pid_file,
            log_file=proxy_log,
        )

        # 6) wait until OSWorld responds via the proxy.
        self.wait_ready(f"http://127.0.0.1:{host_port}/platform")

        rec = _VMRecord(
            vm_id=clone_name,
            role="clone",
            overlay_path=clone_overlay,
            backing_path=frozen_disk,
            xml_path=None,
            ip="127.0.0.1",
            port=host_port,
            guest_ip=src.guest_ip,
            guest_mac=src.guest_mac,
            bridge=bridge,
            host_bridge_ip=host_bridge_ip,
            mem_file=clone_mem,
            proxy_pid=proxy_pid,
            proxy_pid_file=proxy_pid_file,
            proxy_log=proxy_log,
            chain_files=[clone_overlay, clone_mem],
        )
        self._records[clone_name] = rec
        logger.info(
            "live-cloned %s -> %s reachable at 127.0.0.1:%d (bridge=%s, host_ip=%s)",
            src.vm_id, clone_name, host_port, bridge, host_bridge_ip,
        )
        return rec

    def shutdown(self, vm_ids: List[str]) -> None:
        for vm_id in vm_ids:
            rec = self._records.pop(vm_id, None)

            if rec is not None and not rec.owned:
                # Adopted domain — caller owns its lifecycle. Drop our
                # record but leave the libvirt domain + disk untouched.
                logger.info("releasing adopted VM %s (not destroying)", vm_id)
                continue

            if rec is not None and rec.role == "clone":
                self._detach_proxy(rec)

            try:
                self._virsh("destroy", vm_id, check=False)
                self._virsh("undefine", vm_id, check=False)
            except Exception as e:
                logger.warning("shutdown of %s: virsh raised %s", vm_id, e)

            if rec is None:
                continue

            if rec.role == "clone" and rec.bridge:
                self._destroy_bridge(rec.bridge)
                if rec.host_bridge_ip:
                    self._used_host_ips.discard(rec.host_bridge_ip)
                self._used_host_ports.discard(rec.port)

            # `chain_files` is, by construction, only the files this VM
            # exclusively owns (current overlay + auxiliary). Frozen ancestors
            # were transferred out of the list at pivot time, so deleting
            # everything here is safe — no cross-VM check needed.
            for path in rec.chain_files:
                try:
                    if os.path.exists(path):
                        os.unlink(path)
                except OSError as e:
                    logger.warning("could not delete %s: %s", path, e)

            for aux in (rec.proxy_pid_file, rec.proxy_log):
                if aux and os.path.exists(aux):
                    try:
                        os.unlink(aux)
                    except OSError:
                        pass

            logger.info("shut down VM %s", vm_id)

    def get_ip(self, vm_id: str) -> str:
        """Host-reachable IP. Source: guest IP. Clone: 127.0.0.1."""
        rec = self._records.get(vm_id)
        if rec is None:
            raise KeyError(vm_id)
        return rec.ip

    def get_endpoint(self, vm_id: str) -> str:
        rec = self._records[vm_id]
        return f"{rec.ip}:{rec.port}"

    # -- internals: allocation ----------------------------------------------

    def _alloc_host_ip(self) -> str:
        for last in self._host_ip_range:
            ip = f"{_HOST_IP_PREFIX}.{last}"
            if ip in self._used_host_ips:
                continue
            if self._ip_is_in_use_on_host(ip):
                continue
            self._used_host_ips.add(ip)
            return ip
        raise RuntimeError(
            f"no free host bridge IPs in {_HOST_IP_PREFIX}.{self._host_ip_range.start}-"
            f"{self._host_ip_range.stop - 1}"
        )

    def _alloc_host_port(self) -> int:
        for port in self._host_port_range:
            if port in self._used_host_ports:
                continue
            if self._port_is_in_use(port):
                continue
            self._used_host_ports.add(port)
            return port
        raise RuntimeError(
            f"no free host ports in {self._host_port_range.start}-"
            f"{self._host_port_range.stop - 1}"
        )

    @staticmethod
    def _ip_is_in_use_on_host(ip: str) -> bool:
        # Any local interface already carrying this IP?
        r = subprocess.run(
            ["ip", "-4", "-o", "addr"], text=True, capture_output=True
        )
        if r.returncode == 0 and f" {ip}/" in r.stdout:
            return True
        # Any neighbour we've ARPed (i.e. another VM holds the lease)?
        r = subprocess.run(
            ["ip", "neigh", "show", ip], text=True, capture_output=True
        )
        if r.returncode == 0 and r.stdout.strip():
            # Reachable / stale / etc. — assume in-use.
            return True
        return False

    @staticmethod
    def _port_is_in_use(port: int) -> bool:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            s.close()
            return False
        except OSError:
            return True

    # -- internals: bridge --------------------------------------------------

    def _make_bridge(self, name: str, host_ip: str) -> None:
        existing = subprocess.run(["ip", "link", "show", name], capture_output=True)
        if existing.returncode != 0:
            self._run(["ip", "link", "add", name, "type", "bridge"])
        # No STP, no forward delay — bridge starts forwarding immediately.
        self._run(
            ["ip", "link", "set", "dev", name, "type", "bridge",
             "forward_delay", "0", "stp_state", "0"],
            check=False,
        )
        self._run(["ip", "link", "set", name, "up"])
        # /32 host-side IP avoids colliding with virbr0's 192.168.122.0/24 route.
        self._run(["ip", "addr", "replace", f"{host_ip}/32", "dev", name])
        # Loose reverse-path filtering: clone replies arrive on this bridge
        # but main 192.168.122.0/24 route is via virbr0; strict rp_filter
        # would drop them as martians.
        self._run(["sysctl", "-q", f"net.ipv4.conf.{name}.rp_filter=2"], check=False)
        self._run(["sysctl", "-q", "net.ipv4.conf.all.rp_filter=2"], check=False)
        logger.debug("bridge %s up with /32 host IP %s", name, host_ip)

    def _destroy_bridge(self, name: str) -> None:
        self._run(["ip", "link", "del", name], check=False)

    # -- internals: save-image binary patch ---------------------------------

    @staticmethod
    def _read_save_header(path: str) -> dict:
        with open(path, "rb") as f:
            head = f.read(_HEADER_SIZE)
        if head[:16] != _SAVE_MAGIC:
            raise ValueError(f"not a libvirt save image: magic={head[:16]!r}")
        version = int.from_bytes(head[16:20], "little")
        data_len = int.from_bytes(head[20:24], "little")
        was_running = int.from_bytes(head[24:28], "little")
        compressed = int.from_bytes(head[28:32], "little")
        cookie_offset = int.from_bytes(head[32:36], "little")
        if version != 2:
            raise ValueError(f"unexpected save version {version} (only v2 supported)")
        if compressed != 0:
            raise ValueError("compressed save image not supported")
        return {
            "data_len": data_len,
            "was_running": was_running,
            "cookie_offset": cookie_offset,
            "header_bytes": head,
        }

    @staticmethod
    def _split_data_region(region: bytes):
        nul1 = region.find(b"\x00")
        if nul1 < 0:
            raise ValueError("no NUL terminator after domain XML")
        domain_xml = region[:nul1]
        rest = region[nul1 + 1:]
        nul2 = rest.find(b"\x00")
        cookie = rest[:nul2] if nul2 >= 0 else rest
        return domain_xml, cookie

    @staticmethod
    def _mutate_domain_xml(
        domain_xml_bytes: bytes,
        new_name: str,
        new_uuid: str,
        new_disk: str,
        new_bridge: str,
    ) -> bytes:
        tree = ET.ElementTree(ET.fromstring(domain_xml_bytes))
        root = tree.getroot()
        root.find("name").text = new_name
        root.find("uuid").text = new_uuid
        for disk in root.findall(".//disk[@device='disk']"):
            src = disk.find("source")
            if src is not None:
                src.set("file", new_disk)
                src.attrib.pop("index", None)
            # Strip ALL <backingStore> — partial chain breaks apparmor.
            # See plan §9.4 gotcha #2.
            for bs in list(disk.findall("backingStore")):
                disk.remove(bs)
        # Switch NIC to a per-clone bridge.
        for iface in root.findall(".//interface"):
            t = iface.get("type")
            src = iface.find("source")
            if t == "network" and src is not None:
                iface.set("type", "bridge")
                src.attrib.clear()
                src.set("bridge", new_bridge)
            elif t == "bridge" and src is not None:
                src.set("bridge", new_bridge)
        return ET.tostring(root, encoding="utf-8")

    def _patch_save_image(
        self,
        path: str,
        new_name: str,
        new_uuid: str,
        new_disk: str,
        new_bridge: str,
    ) -> None:
        hdr = self._read_save_header(path)
        data_len = hdr["data_len"]

        with open(path, "rb") as f:
            f.seek(_HEADER_SIZE)
            region = f.read(data_len)
        domain_xml, cookie = self._split_data_region(region)
        new_xml = self._mutate_domain_xml(
            domain_xml, new_name, new_uuid, new_disk, new_bridge
        )

        payload = new_xml + b"\x00" + cookie + b"\x00"
        if len(payload) > data_len:
            raise RuntimeError(
                f"new XML too large: {len(payload)} > data_len {data_len}"
            )
        new_region = payload + b"\x00" * (data_len - len(payload))
        new_cookie_offset = len(new_xml) + 1

        new_header = bytearray(hdr["header_bytes"])
        new_header[32:36] = new_cookie_offset.to_bytes(4, "little")

        with open(path, "r+b") as f:
            f.seek(0)
            f.write(bytes(new_header))
            f.seek(_HEADER_SIZE)
            f.write(new_region)

    # -- internals: proxy attach -------------------------------------------

    def _attach_proxy(
        self,
        clone_name: str,
        bridge: str,
        host_port: int,
        guest_ip: str,
        guest_mac: str,
        pid_file: str,
        log_file: str,
    ) -> int:
        """Install static ARP + spawn the bridge-bound TCP proxy."""
        self._run([
            "ip", "neigh", "replace", guest_ip, "lladdr", guest_mac,
            "dev", bridge, "nud", "permanent",
        ])

        log_fh = open(log_file, "ab")
        # Run as a plain script (not `python -m`) so we bypass the agents
        # package __init__.py, which eagerly imports modules that pull in
        # heavy non-runtime deps (e.g. pytesseract).
        proxy_script = os.path.join(os.path.dirname(__file__), "kvm_proxy.py")
        proxy_cmd = [
            sys.executable, proxy_script,
            "--bridge", bridge,
            "--port", str(host_port),
            "--target", f"{guest_ip}:5000",
        ]
        proc = subprocess.Popen(
            proxy_cmd,
            stdout=log_fh, stderr=log_fh, stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        with open(pid_file, "w") as f:
            f.write(str(proc.pid))
        # Give the proxy a beat to bind/listen; verify it didn't immediately exit.
        time.sleep(0.4)
        if proc.poll() is not None:
            raise RuntimeError(
                f"kvm_proxy exited rc={proc.returncode}; see {log_file}"
            )
        logger.debug(
            "proxy pid=%d :%d -> %s:5000 via %s (clone=%s)",
            proc.pid, host_port, guest_ip, bridge, clone_name,
        )
        return proc.pid

    def _detach_proxy(self, rec: _VMRecord) -> None:
        if rec.proxy_pid:
            try:
                os.kill(rec.proxy_pid, 15)
            except OSError:
                pass
        if rec.bridge and rec.guest_ip:
            self._run(
                ["ip", "neigh", "del", rec.guest_ip, "dev", rec.bridge],
                check=False,
            )

    # -- internals: misc ----------------------------------------------------

    @staticmethod
    def _chmod_world_read(path: str) -> None:
        try:
            os.chmod(path, 0o644)
        except OSError as e:
            logger.warning("could not chmod %s: %s", path, e)

    def _current_disk_source(self, name: str) -> str:
        result = self._virsh("domblklist", name, "--details")
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[2] == "vda":
                return parts[3]
        raise RuntimeError(f"could not find vda disk source for {name}")

    @staticmethod
    def _backing_of(qcow2_path: str) -> Optional[str]:
        import json as _json
        r = subprocess.run(
            ["qemu-img", "info", "-U", "--output=json", qcow2_path],
            text=True, capture_output=True,
        )
        if r.returncode != 0:
            return None
        info = _json.loads(r.stdout)
        bf = info.get("full-backing-filename") or info.get("backing-filename")
        return bf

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

    def wait_ready(self, url: str, timeout: Optional[float] = None) -> None:
        """Poll an OSWorld /platform endpoint until it returns 200."""
        timeout = timeout if timeout is not None else self.ready_timeout
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = requests.get(url, timeout=5)
                if r.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(2)
        raise TimeoutError(f"OSWorld API at {url} not ready within {timeout}s")
