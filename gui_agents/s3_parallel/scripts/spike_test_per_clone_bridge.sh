#!/usr/bin/env bash
# End-to-end test of per-clone bridge networking. Run in YOUR terminal as:
#   sudo -E bash gui_agents/s3_parallel/scripts/spike_test_per_clone_bridge.sh
#
# Validates: clone runs concurrently with source on its own L2 segment,
# host reaches clone via localhost:15001, source still reachable on its
# original IP, neither sees the other's traffic.
#
# Idempotent: pre-cleans any prior u0net1 clone/bridge before starting.

set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="$HERE/spike_live_clone.py"

export SPIKE_SRC=Ubuntu0
# Unique per-run TAG so we never collide with the source's currently-pivoted
# disk file. snapshot-create-as pivots the SOURCE onto SNAP_DISK
# (=$WORK/$SRC.$TAG.qcow2); deleting that file while the source is still
# running silently breaks libvirt's path resolution and any future save
# operation fails with `bdrv_inactivate_all() failed`. Prior session burned
# us this way (see plan §9). Unique TAGs sidestep it; the leftover frozen
# overlays accumulate but are harmless.
export SPIKE_TAG="net$(date +%s)"
export SPIKE_CLONE_NAME=u0net
# Port 15001+ is taken by conmon/podman containers on this host; default 28001.
export SPIKE_CLONE_PORT=28001
WORK=/mnt/kvm_spike_mem
BRIDGE=vbr-u0net   # _bridge_name(u0net) → vbr-u0net
SRC_IP=192.168.122.198

echo "================================================================"
echo "STEP 0: pre-clean prior clone state (DO NOT touch source's pivoted disk)"
echo "================================================================"
python3 "$SCRIPT" cleanup 2>&1 | tail -5
# DO NOT rm SNAP_DISK / SOURCE_MEM — the source pivots onto them and they
# stay live for the source's lifetime. We use a unique per-run SPIKE_TAG so
# this run's snapshot files won't exist yet.

echo
echo "================================================================"
echo "STEP 1: source state before snapshot"
echo "================================================================"
virsh list --state-running
echo "Ubuntu0 IP: $(virsh domifaddr Ubuntu0 2>/dev/null | awk '/ipv4/{print $4}')"
SRC_RESP_BEFORE=$(curl -s --max-time 3 "http://${SRC_IP}:5000/platform" || echo "FAILED")
echo "Source platform response: $SRC_RESP_BEFORE"

echo
echo "================================================================"
echo "STEP 2: make-net (create bridge $BRIDGE)"
echo "================================================================"
python3 "$SCRIPT" make-net
ip -br link show "$BRIDGE"
ip -br addr show "$BRIDGE"

echo
echo "================================================================"
echo "STEP 3: snapshot Ubuntu0 (disk+memory, atomic, no-metadata)"
echo "================================================================"
python3 "$SCRIPT" snapshot
ls -la "$WORK/${SPIKE_SRC}.${SPIKE_TAG}.qcow2" "$WORK/${SPIKE_SRC}.${SPIKE_TAG}.mem"
# libvirt may write mem dump as root:root 0600; ensure user can read it
chmod 644 "$WORK/${SPIKE_SRC}.${SPIKE_TAG}.mem" 2>/dev/null || true

echo
echo "================================================================"
echo "STEP 4: rewrite-binary --bridge $BRIDGE"
echo "================================================================"
python3 "$SCRIPT" rewrite-binary --bridge "$BRIDGE"

echo
echo "================================================================"
echo "STEP 5: restore-pair (boot clone alongside source)"
echo "================================================================"
python3 "$SCRIPT" restore-pair
sleep 1
virsh list --state-running

echo
echo "================================================================"
echo "STEP 6: attach (static ARP + bridge-bound proxy)"
echo "================================================================"
if ! python3 "$SCRIPT" attach; then
    echo "ATTACH FAILED — running cleanup and aborting."
    python3 "$SCRIPT" cleanup 2>&1 | tail -5
    exit 1
fi
sleep 0.5
echo "--- ip neigh ---"
ip neigh show dev "$BRIDGE"
echo "--- bridge fdb ---"
bridge fdb show br "$BRIDGE" 2>&1 | head -10
echo "--- proxy listener ---"
ss -tlnp 2>&1 | grep -E ":${SPIKE_CLONE_PORT}\b" || echo "no listener on :${SPIKE_CLONE_PORT}"
echo "--- proxy log tail ---"
tail -5 "$WORK/proxy-${SPIKE_CLONE_NAME}.log" 2>&1 || true

echo
echo "================================================================"
echo "STEP 7: VERIFY both source and clone respond independently"
echo "================================================================"
echo "--- source via direct IP (should hit Ubuntu0) ---"
SRC_RESP_AFTER=$(curl -s --max-time 5 "http://${SRC_IP}:5000/platform" || echo "FAILED")
echo "$SRC_RESP_AFTER"
echo
echo "--- clone via host port forward (should hit clone) ---"
CLONE_RESP=$(curl -s --max-time 5 "http://127.0.0.1:${SPIKE_CLONE_PORT}/platform" || echo "FAILED")
echo "$CLONE_RESP"
echo
echo "--- plant a marker on the CLONE only, then re-query both ---"
MARKER="bridge-test-$(date +%s)"
curl -s --max-time 5 -X POST "http://127.0.0.1:${SPIKE_CLONE_PORT}/execute" \
  -H 'Content-Type: application/json' \
  -d "{\"command\": \"echo $MARKER > /tmp/clone_only && hostname && cat /tmp/clone_only\", \"shell\": true}" \
  || echo "FAILED"
echo
echo "--- ask source if it has /tmp/clone_only (it should NOT) ---"
curl -s --max-time 5 -X POST "http://${SRC_IP}:5000/execute" \
  -H 'Content-Type: application/json' \
  -d '{"command": "ls -la /tmp/clone_only 2>&1; hostname", "shell": true}' \
  || echo "FAILED"
echo
echo "--- ask clone again if it has /tmp/clone_only (it SHOULD) ---"
curl -s --max-time 5 -X POST "http://127.0.0.1:${SPIKE_CLONE_PORT}/execute" \
  -H 'Content-Type: application/json' \
  -d '{"command": "ls -la /tmp/clone_only 2>&1; hostname", "shell": true}' \
  || echo "FAILED"

echo
echo "================================================================"
echo "STEP 8: cleanup"
echo "================================================================"
python3 "$SCRIPT" cleanup 2>&1 | tail -10
ip -br link show "$BRIDGE" 2>&1 || echo "(bridge gone)"

echo
echo "================================================================"
echo "DONE"
echo "================================================================"
