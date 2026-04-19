import abc
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class VMHandle:
    vm_id: str


class VMInterface(abc.ABC):
    @abc.abstractmethod
    def spawn_vms(self, n: int) -> List[VMHandle]:
        raise NotImplementedError

    @abc.abstractmethod
    def clone_vm(self, handle: VMHandle, n: int) -> List[VMHandle]:
        raise NotImplementedError

    @abc.abstractmethod
    def make_branch_env(self, handle: VMHandle):
        raise NotImplementedError

    @abc.abstractmethod
    def get_observation(self, handle: VMHandle) -> Dict:
        raise NotImplementedError

    @abc.abstractmethod
    def step(self, handle: VMHandle, action_code: str) -> Tuple[Dict, float, bool, Dict]:
        raise NotImplementedError

    @abc.abstractmethod
    def shutdown_vms(self, handles: List[VMHandle]) -> None:
        raise NotImplementedError
