from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TrajectoryStep:
    turn_count: int
    screenshot: bytes
    action_code: str
    plan: str
    reflection: Optional[str]


@dataclass
class Trajectory:
    branch_id: int
    initial_screenshot: Optional[bytes]
    steps: List[TrajectoryStep]
    final_screenshot: Optional[bytes]
    is_done: bool
    is_failed: bool
