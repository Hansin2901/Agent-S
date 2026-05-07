"""VMInterface adapter for KVM/libvirt-backed branch fan-out.

Thin wrapper around `KVMImageManager`. Reuses OSWorld's `PythonController`
for in-VM action execution and observation gathering — same HTTP API as
`DesktopEnv`.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Dict, List, Optional, Tuple

from desktop_env.controllers.python import PythonController

from gui_agents.s3_parallel.agents.kvm_image_manager import (
    KVMImageManager,
    _VMRecord,
)
from gui_agents.s3_parallel.agents.vm_interface import VMHandle, VMInterface

logger = logging.getLogger(__name__)


class _BranchEnv:
    """Duck-typed env for `grounding_agent.env`. Only `.controller` is used."""

    def __init__(self, controller: PythonController):
        self.controller = controller


class KVMVMInterface(VMInterface):
    def __init__(
        self,
        image_manager: KVMImageManager,
        require_a11y_tree: bool = True,
        action_pause_seconds: float = 2.0,
        wait_action_seconds: float = 2.0,
        adopt_source_name: Optional[str] = None,
    ):
        """If `adopt_source_name` is set, `spawn_vms(1)` adopts that
        already-running libvirt domain (e.g. "Ubuntu0") instead of booting
        a fresh VM from a base qcow2. Lets the orchestrator drive a
        hand-managed round-0 source. n>1 with adopt is rejected (we only
        have one existing domain to adopt)."""
        self.mgr = image_manager
        self.require_a11y_tree = require_a11y_tree
        self.action_pause_seconds = action_pause_seconds
        self.wait_action_seconds = wait_action_seconds
        self.adopt_source_name = adopt_source_name
        self._records: Dict[str, _VMRecord] = {}
        self._controllers: Dict[str, PythonController] = {}
        self._round = 0

    # -- factories ----------------------------------------------------------

    def _controller(self, vm_id: str) -> PythonController:
        if vm_id not in self._controllers:
            rec = self._records[vm_id]
            # rec.ip / rec.port: source = guest IP:5000, clone = 127.0.0.1:host_port.
            self._controllers[vm_id] = PythonController(
                vm_ip=rec.ip, server_port=rec.port
            )
        return self._controllers[vm_id]

    # -- VMInterface methods ------------------------------------------------

    def spawn_vms(self, n: int) -> List[VMHandle]:
        if self.adopt_source_name is not None:
            if n != 1:
                raise ValueError(
                    f"adopt-mode only supports n=1 (got n={n}); the orchestrator "
                    f"calls spawn_vms(1) for round-0 seeding"
                )
            rec = self.mgr.adopt(self.adopt_source_name)
            self._records[rec.vm_id] = rec
            return [VMHandle(rec.vm_id)]

        handles: List[VMHandle] = []
        for _ in range(n):
            name = f"src-{uuid.uuid4().hex[:8]}"
            rec = self.mgr.spawn(name)
            self._records[rec.vm_id] = rec
            handles.append(VMHandle(rec.vm_id))
        return handles

    def clone_vm(self, handle: VMHandle, n: int) -> List[VMHandle]:
        self._round += 1
        round_tag = f"r{self._round}"
        clones = self.mgr.clone(handle.vm_id, n, round_tag)
        # The source's overlay rotated; flush its controller cache so we
        # rebuild against the same IP next call (IP doesn't change but be safe).
        self._controllers.pop(handle.vm_id, None)
        out: List[VMHandle] = []
        for rec in clones:
            self._records[rec.vm_id] = rec
            out.append(VMHandle(rec.vm_id))
        return out

    def make_branch_env(self, handle: VMHandle) -> _BranchEnv:
        return _BranchEnv(self._controller(handle.vm_id))

    def get_observation(self, handle: VMHandle) -> Dict:
        controller = self._controller(handle.vm_id)
        obs: Dict = {"screenshot": controller.get_screenshot()}
        if self.require_a11y_tree:
            obs["accessibility_tree"] = controller.get_accessibility_tree()
        return obs

    def step(
        self, handle: VMHandle, action_code: str
    ) -> Tuple[Dict, float, bool, Dict]:
        controller = self._controller(handle.vm_id)

        upper = action_code.strip().upper() if isinstance(action_code, str) else None
        done = False
        info: Dict = {}

        if upper in ("WAIT", "FAIL", "DONE"):
            if upper == "WAIT":
                time.sleep(self.wait_action_seconds)
            elif upper == "FAIL":
                done = True
                info = {"fail": True}
            else:
                done = True
                info = {"done": True}
        else:
            try:
                controller.execute_python_command(action_code)
            except Exception:
                logger.exception("step execute_python_command failed for %s", handle.vm_id)

        time.sleep(self.action_pause_seconds)
        return self.get_observation(handle), 0.0, done, info

    def shutdown_vms(self, handles: List[VMHandle]) -> None:
        ids = [h.vm_id for h in handles]
        for vm_id in ids:
            self._controllers.pop(vm_id, None)
            self._records.pop(vm_id, None)
        self.mgr.shutdown(ids)
