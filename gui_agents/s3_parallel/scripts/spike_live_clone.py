#!/usr/bin/env python3
"""Spike: live-clone a running KVM domain by rewriting the embedded XML in
libvirt's save-image file.

Question we want to answer: can we use `virsh save-image-edit` (or a binary
patch) to swap a saved memory dump's identity (name/uuid + disk source +
bridge) so that `virsh restore` accepts it as a *different* domain — letting
us run a clone alongside the still-running source?

Typical flow (single clone alongside source):
    sudo -E python3 spike_live_clone.py snapshot           # freeze src-test disk + memory
    sudo -E python3 spike_live_clone.py make-net           # create per-clone bridge
    sudo -E python3 spike_live_clone.py rewrite-binary --bridge $SPIKE_CLONE_BRIDGE
    sudo -E python3 spike_live_clone.py restore-pair       # boot clone alongside source
    sudo -E python3 spike_live_clone.py attach             # static ARP + bridge-bound proxy
    curl -s http://127.0.0.1:15001/platform                # talk to clone
    curl -s http://192.168.122.198:5000/platform           # talk to source
    sudo -E python3 spike_live_clone.py cleanup            # tear it all down

Other subcommands:
    inspect [--file]                dump the embedded XML
    rewrite-edit  [--bridge]        rewrite via save-image-edit (EDITOR trick — known dead end)
    restore-solo                    destroy source, restore clone alone
    detach                          stop proxy + remove static ARP, keep clone running
    destroy-net                     delete the per-clone bridge
    proxy --bridge --port --target  internal: bridge-bound TCP proxy (spawned by `attach`)

Outputs are written to /mnt/kvm_spike_mem/ (project FS is at 99%).
"""
from __future__ import annotations

import argparse
import os
import select
import shutil
import socket
import struct
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET

SRC = os.environ.get("SPIKE_SRC", "src-test")
WORK = os.environ.get("SPIKE_WORK", "/mnt/kvm_spike_mem")
TAG = os.environ.get("SPIKE_TAG", "spike")        # disambiguate multiple rounds
SNAP_DISK = f"{WORK}/{SRC}.{TAG}.qcow2"          # source pivots onto this overlay
SOURCE_MEM = f"{WORK}/{SRC}.{TAG}.mem"           # original mem dump, identity = SRC
CLONE_NAME = os.environ.get("SPIKE_CLONE_NAME", f"{SRC}-clone-{TAG}")
CLONE_MEM = f"{WORK}/{CLONE_NAME}.mem"
CLONE_OVERLAY = f"{WORK}/{CLONE_NAME}.qcow2"

# Per-clone L2 isolation knobs. The clone wakes up at the source's IP/MAC, so
# the only way to run multiple clones (or clone+source) without collisions is
# to give each clone its own Linux bridge. Linux iface names cap at 15 chars.
def _bridge_name(clone_name: str) -> str:
    short = clone_name.replace("_", "-")[:11]
    return f"vbr-{short}"[:15]

CLONE_BRIDGE = os.environ.get("SPIKE_CLONE_BRIDGE", _bridge_name(CLONE_NAME))
# Default port chosen to dodge ranges commonly grabbed by podman/conmon
# (15000-19999) and registered services. Override per-clone with
# SPIKE_CLONE_PORT in production.
CLONE_PORT = int(os.environ.get("SPIKE_CLONE_PORT", "28001"))
SRC_IP = os.environ.get("SPIKE_SRC_IP", "192.168.122.198")  # IP the clone wakes at
# Per-clone host-side IP on the bridge. Assigned as /32 so it does NOT
# conflict with virbr0's 192.168.122.0/24 route. Picked from the high end
# of the subnet to avoid colliding with virbr0's DHCP pool (which on this
# host serves .2-.254 — risk of future collision; production should
# shrink the dnsmasq pool to e.g. .2-.200 and reserve .201+ for clone
# host-side IPs). The clone replies to this IP; without it, the kernel
# auto-picks a source the clone can't route back to, and TCP times out.
HOST_BRIDGE_IP = os.environ.get("SPIKE_HOST_BRIDGE_IP", "192.168.122.249")
PROXY_PID_FILE = f"{WORK}/proxy-{CLONE_NAME}.pid"
PROXY_LOG = f"{WORK}/proxy-{CLONE_NAME}.log"
SO_BINDTODEVICE = 25  # asm-generic/socket.h


def run(cmd, check=True, **kw):
    print(f"$ {' '.join(cmd)}")
    r = subprocess.run(cmd, text=True, capture_output=True, **kw)
    if r.stdout:
        print(r.stdout, end="" if r.stdout.endswith("\n") else "\n")
    if r.stderr:
        print(r.stderr, end="" if r.stderr.endswith("\n") else "\n", file=sys.stderr)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed (rc={r.returncode}): {' '.join(cmd)}")
    return r


def virsh(*args, check=True):
    return run(["virsh", *args], check=check)


# ---------------------------------------------------------------------------
# Snapshot the source: external disk + memory dump, atomic.
# ---------------------------------------------------------------------------


def cmd_snapshot(_):
    os.makedirs(WORK, exist_ok=True)
    # Don't unlink files that might be the source's currently-active disk —
    # qemu would lose track. Instead, abort if SNAP_DISK already exists.
    if os.path.exists(SNAP_DISK):
        sys.exit(f"refuse: {SNAP_DISK} exists; pick a different SPIKE_WORK or remove it manually if not in use")
    if os.path.exists(SOURCE_MEM):
        os.unlink(SOURCE_MEM)
    snapname = f"spike-{uuid.uuid4().hex[:6]}"
    virsh(
        "snapshot-create-as",
        SRC,
        snapname,
        "--diskspec", f"vda,file={SNAP_DISK},snapshot=external",
        "--memspec", f"file={SOURCE_MEM},snapshot=external",
        "--atomic",
        "--no-metadata",
    )
    print(f"OK — disk pivot: {SNAP_DISK}, mem dump: {SOURCE_MEM}")
    print(f"sizes: disk={os.path.getsize(SNAP_DISK)} mem={os.path.getsize(SOURCE_MEM)}")


# ---------------------------------------------------------------------------
# Inspect the libvirt save-image header & embedded XML.
# ---------------------------------------------------------------------------


def cmd_inspect(args):
    target = args.file or SOURCE_MEM
    if not os.path.exists(target):
        print(f"no such file: {target}", file=sys.stderr)
        sys.exit(1)
    with open(target, "rb") as f:
        head = f.read(64)
    print("first 64 bytes (hex):")
    print(" ".join(f"{b:02x}" for b in head[:32]))
    print(" ".join(f"{b:02x}" for b in head[32:64]))
    print("first 32 bytes (ascii):")
    print(repr(head[:32]))
    # libvirt save format magic occupies bytes 0..15.
    magic = head[:16].rstrip(b"\x00").decode("latin1", errors="replace")
    print(f"magic prefix: {magic!r}")
    # virsh dumps the embedded XML for us — that's the source of truth.
    r = virsh("save-image-dumpxml", target)
    # name + uuid as embedded:
    root = ET.fromstring(r.stdout)
    print(f"embedded <name>: {root.findtext('name')!r}")
    print(f"embedded <uuid>: {root.findtext('uuid')!r}")
    disks = root.findall(".//disk[@device='disk']/source")
    for d in disks:
        print(f"embedded disk source: {d.attrib}")
    iface = root.find(".//interface")
    if iface is not None:
        mac = iface.find("mac")
        src = iface.find("source")
        print(f"embedded MAC: {mac.attrib if mac is not None else None}")
        print(f"embedded iface source: {src.attrib if src is not None else None}")


# ---------------------------------------------------------------------------
# EDITOR-based rewrite: copy mem dump, then run save-image-edit with our own
# EDITOR script that mutates the XML in place.
# ---------------------------------------------------------------------------


# This script is what virsh will exec as $EDITOR. It receives the temp XML
# file as argv[1], mutates it, and writes it back.
EDITOR_SCRIPT = r"""#!/usr/bin/env python3
import os, sys, uuid, xml.etree.ElementTree as ET
path = sys.argv[1]
new_name   = os.environ["SPIKE_NEW_NAME"]
new_uuid   = os.environ["SPIKE_NEW_UUID"]
new_disk   = os.environ["SPIKE_NEW_DISK"]
new_bridge = os.environ.get("SPIKE_NEW_BRIDGE")  # optional
tree = ET.parse(path)
root = tree.getroot()
# Identity
root.find("name").text = new_name
root.find("uuid").text = new_uuid
# Disk source
for src in root.findall(".//disk[@device='disk']/source"):
    src.set("file", new_disk)
# Optionally re-attach NIC to a different bridge.
if new_bridge:
    for iface in root.findall(".//interface"):
        if iface.get("type") == "network":
            net = iface.find("source")
            if net is not None:
                # convert to bridge type
                iface.set("type", "bridge")
                net.attrib.clear()
                net.set("bridge", new_bridge)
        elif iface.get("type") == "bridge":
            src = iface.find("source")
            if src is not None:
                src.set("bridge", new_bridge)
tree.write(path, encoding="unicode")
"""


def _write_editor_script(path):
    with open(path, "w") as f:
        f.write(EDITOR_SCRIPT)
    os.chmod(path, 0o755)


def cmd_rewrite_edit(args):
    if not os.path.exists(SOURCE_MEM):
        sys.exit(f"missing source mem dump {SOURCE_MEM}; run 'snapshot' first")
    # Fresh per-clone copy.
    shutil.copyfile(SOURCE_MEM, CLONE_MEM)
    # Per-clone disk overlay backed by the frozen source disk file.
    # The source pivoted off SNAP_DISK's *predecessor*, which is whatever the
    # source was writing to before snapshot-create-as. We need that file.
    frozen = _frozen_disk_for_source()
    if os.path.exists(CLONE_OVERLAY):
        os.unlink(CLONE_OVERLAY)
    run(["qemu-img", "create", "-f", "qcow2", "-F", "qcow2", "-b", frozen, CLONE_OVERLAY])

    editor_path = f"{WORK}/_editor.py"
    _write_editor_script(editor_path)
    new_uuid = str(uuid.uuid4())
    env = os.environ.copy()
    env.update({
        "SPIKE_NEW_NAME": CLONE_NAME,
        "SPIKE_NEW_UUID": new_uuid,
        "SPIKE_NEW_DISK": CLONE_OVERLAY,
        "EDITOR": editor_path,
        "VISUAL": editor_path,
    })
    if args.bridge:
        env["SPIKE_NEW_BRIDGE"] = args.bridge

    print(f"running save-image-edit with EDITOR={editor_path}")
    r = subprocess.run(["virsh", "save-image-edit", CLONE_MEM], env=env,
                       text=True, capture_output=True)
    print(r.stdout)
    print(r.stderr, file=sys.stderr)
    if r.returncode != 0:
        print(f"\nsave-image-edit FAILED (rc={r.returncode}). "
              "Falling back to binary-patch is the next step.", file=sys.stderr)
        sys.exit(2)

    # Verify the embedded XML now reflects the new identity.
    r = virsh("save-image-dumpxml", CLONE_MEM)
    root = ET.fromstring(r.stdout)
    print("\nAfter rewrite, embedded XML reports:")
    print(f"  name = {root.findtext('name')!r}")
    print(f"  uuid = {root.findtext('uuid')!r}")
    for d in root.findall(".//disk[@device='disk']/source"):
        print(f"  disk = {d.attrib}")
    print(f"\nclone overlay: {CLONE_OVERLAY}")
    print(f"clone mem:     {CLONE_MEM}")


def _frozen_disk_for_source():
    """The disk file that source was using *before* the spike snapshot, now
    the read-only backing for the new SNAP_DISK overlay."""
    r = run(["qemu-img", "info", "-U", "--output=json", SNAP_DISK])
    import json
    info = json.loads(r.stdout)
    bf = info.get("backing-filename") or info.get("full-backing-filename")
    if not bf:
        sys.exit(f"could not determine backing of {SNAP_DISK}")
    if not os.path.isabs(bf):
        bf = os.path.join(os.path.dirname(SNAP_DISK), bf)
    print(f"frozen backing for source = {bf}")
    return bf


# ---------------------------------------------------------------------------
# Restore paths.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Binary-patch rewrite — bypasses libvirt's name/uuid equality check.
#
# Save-image layout (libvirt format "LibvirtQemudSave" v2):
#   offset 0..15   : magic = b"LibvirtQemudSave"
#   offset 16..19  : u32 LE  version (= 2)
#   offset 20..23  : u32 LE  data_len  (bytes reserved for the XML region)
#   offset 24..27  : u32 LE  was_running
#   offset 28..31  : u32 LE  compressed
#   offset 32..35  : u32 LE  cookieOffset  (offset of <cookie> within data region,
#                                            i.e. len(domain_xml) + 1)
#   offset 36..91  : u32[14] unused (zero)
#   offset 92..(92+data_len)  : data region
#       laid out as:  <domain ...>...\n\x00<cookie>...\n\x00<NUL-padding>
#   offset 92+data_len..end   : qemu migration stream
#
# The trick: data_len is fixed and there's slack in the NUL-padding, so we can
# rewrite the domain XML (with new name/uuid/disk/bridge) WITHOUT changing the
# header or the qemu data offset. libvirt's restore reads the XML straight out
# of this region — there is no equality check on a raw `virsh restore` (without
# --xml), so the rewritten file is treated as the original save of a different
# domain.
# ---------------------------------------------------------------------------


HEADER_SIZE = 92
SAVE_MAGIC = b"LibvirtQemudSave"


def _read_save_header(path):
    with open(path, "rb") as f:
        head = f.read(HEADER_SIZE)
    if head[:16] != SAVE_MAGIC:
        raise ValueError(f"not a libvirt save image: magic={head[:16]!r}")
    version = int.from_bytes(head[16:20], "little")
    data_len = int.from_bytes(head[20:24], "little")
    was_running = int.from_bytes(head[24:28], "little")
    compressed = int.from_bytes(head[28:32], "little")
    cookie_offset = int.from_bytes(head[32:36], "little")
    if version != 2:
        raise ValueError(f"unexpected save format version {version}; spike only handles v2")
    if compressed != 0:
        raise ValueError("compressed save image — spike does not handle compression")
    return {
        "version": version,
        "data_len": data_len,
        "was_running": was_running,
        "cookie_offset": cookie_offset,
        "header_bytes": head,
    }


def _split_data_region(region):
    """Return (domain_xml_bytes, cookie_bytes, tail_bytes)."""
    # find first NUL after the domain xml
    nul1 = region.find(b"\x00")
    if nul1 < 0:
        raise ValueError("no NUL terminator after domain XML")
    domain_xml = region[:nul1]
    rest = region[nul1 + 1:]
    nul2 = rest.find(b"\x00")
    cookie = rest[:nul2] if nul2 >= 0 else rest
    tail = rest[nul2 + 1:] if nul2 >= 0 else b""
    return domain_xml, cookie, tail


def _mutate_domain_xml(domain_xml_bytes, new_name, new_uuid, new_disk, new_bridge=None, new_mac=None):
    tree = ET.ElementTree(ET.fromstring(domain_xml_bytes))
    root = tree.getroot()
    root.find("name").text = new_name
    root.find("uuid").text = new_uuid
    for disk in root.findall(".//disk[@device='disk']"):
        # Top-level disk source → new clone overlay.
        src = disk.find("source")
        if src is not None:
            src.set("file", new_disk)
            src.attrib.pop("index", None)
        # Strip ALL <backingStore> elements. If left in place with a partial
        # chain, libvirt's apparmor profile only covers the listed files —
        # but qemu still opens the full physical chain via qcow2 metadata,
        # and the deepest open fails with "Permission denied". Removing
        # backingStore forces libvirt to walk the chain itself at restore
        # and grant access to every file. (We saw this fail when the
        # source had a multi-level chain after a snapshot+blockcopy.)
        for bs in list(disk.findall("backingStore")):
            disk.remove(bs)
    if new_bridge:
        for iface in root.findall(".//interface"):
            t = iface.get("type")
            src = iface.find("source")
            if t == "network" and src is not None:
                iface.set("type", "bridge")
                src.attrib.clear()
                src.set("bridge", new_bridge)
            elif t == "bridge" and src is not None:
                src.set("bridge", new_bridge)
    if new_mac:
        for iface in root.findall(".//interface"):
            mac = iface.find("mac")
            if mac is not None:
                mac.set("address", new_mac)
    # Drop runtime-assigned alias/address — let libvirt re-assign on restore.
    # (Skipping for now; the source XML's PCI addresses are part of the resumed
    # state and probably must stay identical to the qemu migration stream.)
    return ET.tostring(root, encoding="utf-8")


def cmd_rewrite_binary(args):
    if not os.path.exists(SOURCE_MEM):
        sys.exit(f"missing source mem dump {SOURCE_MEM}; run 'snapshot' first")
    shutil.copyfile(SOURCE_MEM, CLONE_MEM)
    frozen = _frozen_disk_for_source()
    if os.path.exists(CLONE_OVERLAY):
        os.unlink(CLONE_OVERLAY)
    run(["qemu-img", "create", "-f", "qcow2", "-F", "qcow2", "-b", frozen, CLONE_OVERLAY])

    hdr = _read_save_header(CLONE_MEM)
    data_len = hdr["data_len"]
    print(f"header: data_len={data_len} cookie_offset={hdr['cookie_offset']} was_running={hdr['was_running']}")

    with open(CLONE_MEM, "rb") as f:
        f.seek(HEADER_SIZE)
        region = f.read(data_len)

    domain_xml, cookie, _padding = _split_data_region(region)
    print(f"original domain xml: {len(domain_xml)} bytes; cookie: {len(cookie)} bytes")

    new_uuid = str(uuid.uuid4())
    new_xml = _mutate_domain_xml(
        domain_xml,
        new_name=CLONE_NAME,
        new_uuid=new_uuid,
        new_disk=CLONE_OVERLAY,
        new_bridge=args.bridge,
        new_mac=args.mac,
    )
    print(f"rewritten domain xml: {len(new_xml)} bytes")

    # Layout: [new_xml]\x00[cookie]\x00[NUL pad up to data_len]
    payload = new_xml + b"\x00" + cookie + b"\x00"
    if len(payload) > data_len:
        sys.exit(f"new XML too large: {len(payload)} > data_len {data_len}")
    new_region = payload + b"\x00" * (data_len - len(payload))
    new_cookie_offset = len(new_xml) + 1

    # Patch in place: header (with new cookie_offset) + new region; leave qemu data alone.
    new_header = bytearray(hdr["header_bytes"])
    new_header[32:36] = new_cookie_offset.to_bytes(4, "little")

    with open(CLONE_MEM, "r+b") as f:
        f.seek(0)
        f.write(bytes(new_header))
        f.seek(HEADER_SIZE)
        f.write(new_region)

    # Verify libvirt parses the new identity correctly.
    r = virsh("save-image-dumpxml", CLONE_MEM)
    root = ET.fromstring(r.stdout)
    print("\nAfter binary patch, embedded XML reports:")
    print(f"  name = {root.findtext('name')!r}")
    print(f"  uuid = {root.findtext('uuid')!r}")
    for d in root.findall(".//disk[@device='disk']/source"):
        print(f"  disk = {d.attrib}")
    iface = root.find(".//interface")
    if iface is not None:
        src = iface.find("source")
        mac = iface.find("mac")
        print(f"  iface type={iface.get('type')} source={src.attrib if src is not None else None} mac={mac.attrib if mac is not None else None}")


def cmd_restore_solo(_):
    """Destroy source first, then restore the clone. Isolates the libvirt
    API question (does restore accept the rewritten file?) from networking."""
    if _domain_running(SRC):
        print(f"NOTE: {SRC} is running. Run 'cleanup' if you want to keep it; "
              "this command would destroy it. Aborting.")
        sys.exit(1)
    virsh("restore", CLONE_MEM, "--running")
    print("\nrestored. Domain list:")
    virsh("list", "--all")


def cmd_restore_pair(_):
    """Restore the clone while source is still running."""
    if not _domain_running(SRC):
        print(f"source {SRC} is not running — start it first or use restore-solo")
        sys.exit(1)
    virsh("restore", CLONE_MEM, "--running")
    print("\nrestored. Domain list:")
    virsh("list", "--all")


def cmd_make_net(_):
    """Create a bare per-clone Linux bridge with NO host IP, NO DHCP, NO
    forwarding. libvirt's `<interface type='bridge' source=...>` will plug
    the clone's tap into it.

    Why no libvirt <network> wrapper: we don't need DHCP (the clone's IP is
    already baked into the migration stream) or NAT (host initiates all
    traffic). A plain bridge keeps things observable and avoids dnsmasq
    conflicts with virbr0 which already serves 192.168.122.0/24.

    Why no host IP on the bridge: virbr0 already owns the 192.168.122.0/24
    route. Adding a second host IP in that subnet would either collide or
    require policy routing. We instead use SO_BINDTODEVICE in the proxy
    (cmd_proxy) to force outbound traffic onto this bridge regardless of the
    host route table — see cmd_attach.
    """
    name = CLONE_BRIDGE
    r = subprocess.run(["ip", "link", "show", name], capture_output=True)
    if r.returncode == 0:
        print(f"bridge {name} already exists; bringing up")
    else:
        run(["ip", "link", "add", name, "type", "bridge"])
    # forward_delay=0 + stp off so the bridge starts forwarding immediately
    # (no 30s STP listening/learning delay on plug).
    run(["ip", "link", "set", "dev", name, "type", "bridge",
         "forward_delay", "0", "stp_state", "0"], check=False)
    run(["ip", "link", "set", name, "up"])
    # Host-side IP on the bridge. /32 avoids conflicting with virbr0's
    # 192.168.122.0/24 route. The clone routes its TCP reply via its NIC
    # to this IP (any 192.168.122.X is on its locally-connected segment),
    # ARPs for it, host responds (kernel answers ARP for any local IP).
    run(["ip", "addr", "replace", f"{HOST_BRIDGE_IP}/32", "dev", name])
    # Loose reverse-path filtering: the reply from 192.168.122.198 arrives
    # on vbr-u0net, but the host's main route to 192.168.122.0/24 is via
    # virbr0. Strict rp_filter would drop the reply as a "martian"; loose
    # mode (=2) only requires that *some* route exists for the source IP.
    run(["sysctl", "-q", f"net.ipv4.conf.{name}.rp_filter=2"], check=False)
    # Also relax the catch-all `all` knob: kernel uses max(all, iface).
    run(["sysctl", "-q", "net.ipv4.conf.all.rp_filter=2"], check=False)
    print(f"bridge {name} ready: host IP {HOST_BRIDGE_IP}/32, "
          f"rp_filter=loose, no STP, forward_delay=0")


def cmd_destroy_net(_):
    name = CLONE_BRIDGE
    run(["ip", "link", "del", name], check=False)


def _source_mac():
    """The MAC the clone responds to in-memory — same as the source's MAC,
    since it's frozen into the migration stream and our binary patch only
    touches the libvirt-side tap MAC, not the in-guest virtio-net state."""
    # Run virsh quietly: we don't want to spam the multi-KB XML dump every
    # time `attach` fetches the MAC.
    r = subprocess.run(["virsh", "save-image-dumpxml", SOURCE_MEM],
                       text=True, capture_output=True, check=True)
    root = ET.fromstring(r.stdout)
    iface = root.find(".//interface")
    return iface.find("mac").get("address")


def cmd_attach(_):
    """Wire host → clone reachability after `restore-pair` (or `restore-solo`).

    Two pieces:
      1. Static ARP entry on virbr-cloneN: 192.168.122.198 → <source MAC>.
         The bridge will flood inbound frames to the tap until the clone
         emits its first frame and the bridge learns the port. The static
         neigh tells the host kernel which L2 dst-MAC to use without ARPing
         (no host IP on the bridge to ARP from anyway).
      2. A loopback TCP proxy on 127.0.0.1:CLONE_PORT that uses
         SO_BINDTODEVICE to force its outbound socket onto virbr-cloneN.
         Without bindtodevice, the kernel would route 192.168.122.198 via
         virbr0 (the /24 default), reaching the SOURCE instead of the clone.

    Result: `curl localhost:15001/platform` hits the clone's :5000;
    `curl 192.168.122.198:5000/platform` directly still hits the source.
    Both reachable, no source suspension required.
    """
    # Catch port conflict before forking the daemon — much easier to debug
    # than a backgrounded "rc=1, check log" message.
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind(("127.0.0.1", CLONE_PORT))
    except OSError as e:
        probe.close()
        sys.exit(f"port 127.0.0.1:{CLONE_PORT} unavailable ({e}); "
                 f"set SPIKE_CLONE_PORT to an unused port and retry")
    probe.close()

    src_mac = _source_mac()
    print(f"clone in-memory MAC (= source MAC): {src_mac}")
    run(["ip", "neigh", "replace", SRC_IP, "lladdr", src_mac,
         "dev", CLONE_BRIDGE, "nud", "permanent"])

    # Stop any prior proxy.
    if os.path.exists(PROXY_PID_FILE):
        try:
            old = int(open(PROXY_PID_FILE).read().strip())
            os.kill(old, 15)
            print(f"killed prior proxy pid={old}")
        except (OSError, ValueError):
            pass
        os.unlink(PROXY_PID_FILE)

    log = open(PROXY_LOG, "ab")
    p = subprocess.Popen(
        [sys.executable, __file__, "proxy",
         "--bridge", CLONE_BRIDGE,
         "--port", str(CLONE_PORT),
         "--target", f"{SRC_IP}:5000"],
        stdout=log, stderr=log, stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    with open(PROXY_PID_FILE, "w") as f:
        f.write(str(p.pid))
    time.sleep(0.4)
    if p.poll() is not None:
        sys.exit(f"proxy exited rc={p.returncode}; check {PROXY_LOG}")
    print(f"proxy pid={p.pid} listening 127.0.0.1:{CLONE_PORT} "
          f"→ {SRC_IP}:5000 via {CLONE_BRIDGE}")
    print(f"  test: curl -s http://127.0.0.1:{CLONE_PORT}/platform")
    print(f"  log:  {PROXY_LOG}")


def cmd_detach(_):
    if os.path.exists(PROXY_PID_FILE):
        try:
            pid = int(open(PROXY_PID_FILE).read().strip())
            os.kill(pid, 15)
            print(f"killed proxy pid={pid}")
        except (OSError, ValueError) as e:
            print(f"could not kill proxy: {e}")
        os.unlink(PROXY_PID_FILE)
    run(["ip", "neigh", "del", SRC_IP, "dev", CLONE_BRIDGE], check=False)


def cmd_proxy(args):
    """Bridge-bound TCP proxy. Spawned as a daemon by cmd_attach; not
    typically invoked directly. Single process, select-based, handles
    multiple concurrent OSWorld requests."""
    bridge = args.bridge
    port = args.port
    host, target_port = args.target.split(":")
    target_port = int(target_port)

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen(64)
    print(f"[proxy] listen 127.0.0.1:{port} → {host}:{target_port} via {bridge}",
          flush=True)

    pairs = {}  # fd -> peer fd

    def close_pair(a, b):
        for s in (a, b):
            pairs.pop(s, None)
            try:
                s.close()
            except OSError:
                pass

    while True:
        rlist = [listener] + list(pairs.keys())
        try:
            r, _, _ = select.select(rlist, [], [])
        except (KeyboardInterrupt, InterruptedError):
            break
        for s in r:
            if s is listener:
                client, addr = listener.accept()
                upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    upstream.setsockopt(socket.SOL_SOCKET, SO_BINDTODEVICE,
                                        bridge.encode())
                except PermissionError as e:
                    print(f"[proxy] bindtodevice denied: {e}; need root", flush=True)
                    client.close(); upstream.close(); continue
                try:
                    upstream.connect((host, target_port))
                except Exception as e:
                    print(f"[proxy] upstream connect {host}:{target_port}: {e}",
                          flush=True)
                    client.close(); upstream.close(); continue
                pairs[client] = upstream
                pairs[upstream] = client
            else:
                peer = pairs.get(s)
                if peer is None:
                    try: s.close()
                    except OSError: pass
                    continue
                try:
                    data = s.recv(65536)
                except OSError:
                    data = b""
                if not data:
                    close_pair(s, peer)
                    continue
                try:
                    peer.sendall(data)
                except OSError:
                    close_pair(s, peer)


def _domain_running(name):
    r = subprocess.run(["virsh", "domstate", name], text=True, capture_output=True)
    return r.returncode == 0 and "running" in r.stdout


def cmd_cleanup(_):
    cmd_detach(None)
    for name in (CLONE_NAME,):
        subprocess.run(["virsh", "destroy", name], capture_output=True)
        subprocess.run(["virsh", "undefine", name], capture_output=True)
    # Only delete clone artefacts. NEVER touch SNAP_DISK or SOURCE_MEM —
    # the source pivoted onto SNAP_DISK during cmd_snapshot and is still
    # actively writing to it. Deleting it (or letting any caller delete it)
    # leaves the source running on a deleted-but-open inode; the next save
    # operation fails with bdrv_inactivate_all() (see plan §9).
    for p in (CLONE_MEM, CLONE_OVERLAY):
        if p in (SNAP_DISK, SOURCE_MEM):
            print(f"REFUSING to delete {p} (source artefact)")
            continue
        if os.path.exists(p):
            os.unlink(p)
    cmd_destroy_net(None)
    print("cleanup done (source SNAP_DISK and SOURCE_MEM left intact)")


def cmd_all(args):
    cmd_snapshot(args)
    cmd_rewrite_edit(args)
    cmd_inspect(argparse.Namespace(file=CLONE_MEM))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("snapshot").set_defaults(func=cmd_snapshot)
    s = sub.add_parser("inspect"); s.add_argument("--file"); s.set_defaults(func=cmd_inspect)
    s = sub.add_parser("rewrite-edit"); s.add_argument("--bridge"); s.set_defaults(func=cmd_rewrite_edit)
    s = sub.add_parser("rewrite-binary")
    s.add_argument("--bridge"); s.add_argument("--mac")
    s.set_defaults(func=cmd_rewrite_binary)
    sub.add_parser("restore-solo").set_defaults(func=cmd_restore_solo)
    sub.add_parser("restore-pair").set_defaults(func=cmd_restore_pair)
    sub.add_parser("make-net").set_defaults(func=cmd_make_net)
    sub.add_parser("destroy-net").set_defaults(func=cmd_destroy_net)
    sub.add_parser("attach").set_defaults(func=cmd_attach)
    sub.add_parser("detach").set_defaults(func=cmd_detach)
    s = sub.add_parser("proxy")
    s.add_argument("--bridge", required=True)
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--target", required=True, help="HOST:PORT")
    s.set_defaults(func=cmd_proxy)
    sub.add_parser("cleanup").set_defaults(func=cmd_cleanup)
    s = sub.add_parser("all"); s.add_argument("--bridge"); s.set_defaults(func=cmd_all)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
