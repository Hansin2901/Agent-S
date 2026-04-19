import random
from typing import Dict, Optional

from gui_agents.s3_parallel.agents.branch_agent import BranchAgent
from gui_agents.s3_parallel.agents.tot_agent import ToTAgent
from gui_agents.s3_parallel.agents.vm_interface import VMInterface
from gui_agents.s3_parallel.core.trajectory import Trajectory, TrajectoryStep


def bind_vm_to_agent(vm_interface, branch, handle, branch_id):
    branch_env = vm_interface.make_branch_env(handle)
    branch.grounding_agent.env = branch_env
    branch.grounding_agent.obs = vm_interface.get_observation(handle)
    branch.grounding_agent.last_code_agent_result = None
    branch.branch_id = branch_id


class ParallelOrchestrator:
    def __init__(
        self,
        n_branches: int,
        depth: int,
        max_steps: int,
        tot_engine_params: Dict,
        worker_engine_params: Dict,
        grounding_agent_factory,
        grounding_agent_factory_kwargs: Dict,
        platform: str,
        max_trajectory_length: int = 8,
        enable_reflection: bool = True,
        vm_interface: Optional[VMInterface] = None,
    ):
        self.n_branches = n_branches
        self.depth = depth
        self.max_steps = max_steps
        self.worker_engine_params = worker_engine_params
        self.grounding_agent_factory = grounding_agent_factory
        self.grounding_agent_factory_kwargs = grounding_agent_factory_kwargs
        self.platform = platform
        self.max_trajectory_length = max_trajectory_length
        self.enable_reflection = enable_reflection
        self.vm_interface = vm_interface
        self.tot_agent = ToTAgent(tot_engine_params)

    def _extract_single_action(self, actions):
        if (
            isinstance(actions, (list, tuple))
            and len(actions) == 1
            and isinstance(actions[0], str)
        ):
            return actions[0]
        raise ValueError(f"Expected a single action string, got: {actions!r}")

    def _parse_terminal_action(self, action_code: str):
        normalized = action_code.strip().upper()
        if normalized == "DONE":
            return "done"
        if normalized == "FAIL":
            return "fail"
        return None

    def _normalize_selector_output(self, candidate, n_branches: int):
        if not isinstance(candidate, int):
            return None
        if 0 <= candidate < n_branches:
            return candidate
        if 1 <= candidate <= n_branches:
            return candidate - 1
        return None

    def _select_winner_with_retry(self, instruction, trajectories, max_retries=2):
        valid_indices = list(range(len(trajectories)))
        for _ in range(max_retries + 1):
            try:
                candidate = self.tot_agent.select_trajectory(instruction, trajectories)
            except Exception:
                candidate = None

            normalized_idx = self._normalize_selector_output(
                candidate, len(trajectories)
            )
            if normalized_idx is not None:
                return normalized_idx

        return random.choice(valid_indices)

    def _run_branch_terminal_aware(
        self,
        branch,
        handle,
        instruction,
        branch_id,
        round_depth,
    ):
        current_obs = self.vm_interface.get_observation(handle)
        trajectory = Trajectory(
            branch_id=branch_id,
            initial_screenshot=current_obs["screenshot"],
            steps=[],
            final_screenshot=None,
            is_done=False,
            is_failed=False,
        )

        terminal = False
        for turn in range(round_depth):
            if terminal:
                trajectory.steps.append(
                    TrajectoryStep(
                        turn_count=turn,
                        screenshot=current_obs["screenshot"],
                        action_code="# terminal_noop",
                        plan="branch already terminal",
                        reflection=None,
                    )
                )
                continue

            screenshot = current_obs["screenshot"]
            info, actions = branch.predict(instruction, current_obs)
            action_code = self._extract_single_action(actions)
            current_obs, _reward, _env_done, _env_info = self.vm_interface.step(
                handle, action_code
            )

            trajectory.steps.append(
                TrajectoryStep(
                    turn_count=turn,
                    screenshot=screenshot,
                    action_code=action_code,
                    plan=info.get("plan", ""),
                    reflection=info.get("reflection"),
                )
            )

            terminal_kind = self._parse_terminal_action(action_code)
            if terminal_kind == "done":
                trajectory.is_done = True
                terminal = True
            elif terminal_kind == "fail":
                trajectory.is_failed = True
                terminal = True

        trajectory.final_screenshot = current_obs["screenshot"]
        return trajectory
