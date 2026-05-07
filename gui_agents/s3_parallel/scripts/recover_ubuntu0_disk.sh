#!/usr/bin/env bash
# Recovery v2: Ubuntu0's active disk overlay (Ubuntu0.net1.qcow2) was unlinked
# while qemu held it open, leaving qemu running on a deleted inode that
# libvirt can no longer path-resolve. v1 tried to re-link via /proc/PID/fd/N
# but the cross-device check forbids it.
#
# This version uses `virsh blockcopy --shallow --reuse-external --pivot`:
# qemu's drive-mirror block job streams the active overlay's contents to a
# fresh file (read via fd, no path resolution needed), then atomically pivots
# the running domain onto the new file. Source keeps running throughout.
#
# Run as root.

set -u

DEST=/mnt/kvm_spike_mem/Ubuntu0.recovered.qcow2
BACKING=/mnt/kvm_spike_mem/Ubuntu0.r1.qcow2

echo "================================================================"
echo "STEP 1: inspect libvirtd qemu log for Ubuntu0 (last 40 lines)"
echo "================================================================"
LOG=/var/log/libvirt/qemu/Ubuntu0.log
if [[ -r $LOG ]]; then
    tail -40 "$LOG"
else
    echo "(no readable log at $LOG)"
fi

echo
echo "================================================================"
echo "STEP 2: pre-flight"
echo "================================================================"
if [[ ! -e $BACKING ]]; then
    echo "FAIL: backing file $BACKING missing — broader chain damage, abort"
    exit 1
fi
if [[ -e $DEST ]]; then
    echo "removing stale $DEST"
    rm -f "$DEST"
fi

echo "creating fresh shallow overlay $DEST backed by $BACKING"
qemu-img create -f qcow2 -F qcow2 -b "$BACKING" "$DEST"
chown libvirt-qemu:kvm "$DEST" 2>/dev/null || true
chmod 644 "$DEST"
ls -la "$DEST"

echo
echo "================================================================"
echo "STEP 3: virsh blockcopy --shallow --reuse-external --pivot"
echo "================================================================"
# --shallow: only copy the topmost overlay's diff (small, fast)
# --reuse-external: use the file we just qemu-img created, don't let libvirt
#   make one (which would also try to set its backing — and fail because
#   the current active path is unresolvable)
# --pivot: when mirror is in sync, atomically swap to the new file
# --wait: block until job finishes
virsh blockcopy Ubuntu0 vda "$DEST" \
    --shallow --reuse-external --pivot --wait --verbose --transient-job

echo
echo "================================================================"
echo "STEP 4: verify pivot landed"
echo "================================================================"
echo "--- libvirt's view of vda now ---"
virsh dumpxml Ubuntu0 | grep -E "source file=" | head -10
echo
echo "--- qemu fds for qcow2 (should NOT include any (deleted)) ---"
QPID=$(pgrep -fa qemu-system-x86_64 | grep -E "guest=Ubuntu0[, ]" | awk '{print $1}' | head -1)
ls -la /proc/$QPID/fd/ | grep -E '\.qcow2' || true

echo
echo "--- backing chain of $DEST ---"
qemu-img info -U --backing-chain "$DEST" 2>&1 | head -40

echo
echo "Done. If pivot succeeded, snapshot-create-as should work again."
