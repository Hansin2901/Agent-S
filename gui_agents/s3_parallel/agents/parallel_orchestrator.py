import logging
import random
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Optional

from gui_agents.s3_parallel.agents.branch_agent import BranchAgent
from gui_agents.s3_parallel.agents.tot_agent import ToTAgent
from gui_agents.s3_parallel.agents.vm_interface import VMInterface
from gui_agents.s3_parallel.core.trajectory import Trajectory, TrajectoryStep

logger = logging.getLogger(__name__)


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
        branch_round_timeout: Optional[float] = 300.0,
        run_recorder=None,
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
        self.branch_round_timeout = branch_round_timeout
        # Optional persistence hook. When set, called per-round with all
        # branch trajectories so the runner can dump screenshots/plans/
        # actions to disk. None = no-op (back-compat with existing call sites).
        self.run_recorder = run_recorder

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
        if 1 <= candidate <= n_branches:
            return candidate - 1
        return None

    def _select_winner_with_retry(self, instruction, trajectories, max_retries=2):
        valid_indices = list(range(len(trajectories)))
        for attempt in range(max_retries + 1):
            try:
                candidate = self.tot_agent.select_trajectory(instruction, trajectories)
            except Exception:
                logger.warning("selector attempt failed", exc_info=True)
                candidate = None

            normalized_idx = self._normalize_selector_output(
                candidate, len(trajectories)
            )
            if candidate is not None and normalized_idx is None:
                logger.warning(
                    "selector returned invalid candidate %r on attempt %s",
                    candidate,
                    attempt + 1,
                )
            if normalized_idx is not None:
                return normalized_idx

        logger.warning("selector failed after retries; falling back to random winner")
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
        self._set_branch_observation(branch, current_obs)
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
            self._set_branch_observation(branch, current_obs)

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

    def _branch_exception_trajectory(self, branch_id, exc):
        return Trajectory(
            branch_id=branch_id,
            initial_screenshot=None,
            steps=[
                TrajectoryStep(
                    turn_count=0,
                    screenshot=b"",
                    action_code=f"# branch_exception: {type(exc).__name__}",
                    plan="branch worker raised",
                    reflection=str(exc),
                )
            ],
            final_screenshot=None,
            is_done=False,
            is_failed=True,
        )

    def run(self, instruction):
        self._validate_run_configuration()

        master_agent = BranchAgent(
            worker_engine_params=self.worker_engine_params,
            grounding_agent_factory=self.grounding_agent_factory,
            grounding_agent_factory_kwargs=self.grounding_agent_factory_kwargs,
            platform=self.platform,
            max_trajectory_length=self.max_trajectory_length,
            enable_reflection=self.enable_reflection,
        )
        winner_handle = self.vm_interface.spawn_vms(1)[0]

        max_rounds = (self.max_steps + self.depth - 1) // self.depth
        steps_used = 0
        selected_trajectory = None

        try:
            for _round in range(max_rounds):
                round_depth = min(self.depth, self.max_steps - steps_used)
                if round_depth <= 0:
                    break

                if self.n_branches > 1:
                    new_handles = self.vm_interface.clone_vm(
                        winner_handle, self.n_branches - 1
                    )
                else:
                    new_handles = []

                all_handles = [winner_handle] + new_handles
                branches = [master_agent] + [
                    master_agent.clone() for _ in range(self.n_branches - 1)
                ]

                for branch_id in range(self.n_branches):
                    bind_vm_to_agent(
                        self.vm_interface,
                        branches[branch_id],
                        all_handles[branch_id],
                        branch_id=branch_id,
                    )

                trajectories = [None] * self.n_branches
                winner_idx = None

                try:
                    pool = ThreadPoolExecutor(max_workers=self.n_branches)
                    try:
                        future_to_idx = {
                            pool.submit(
                                self._run_branch_terminal_aware,
                                branches[branch_id],
                                all_handles[branch_id],
                                instruction,
                                branch_id,
                                round_depth,
                            ): branch_id
                            for branch_id in range(self.n_branches)
                        }

                        try:
                            completed_futures = as_completed(
                                future_to_idx, timeout=self.branch_round_timeout
                            )
                            for future in completed_futures:
                                branch_id = future_to_idx[future]
                                trajectories[branch_id] = self._future_trajectory(
                                    branch_id, future
                                )
                        except FuturesTimeoutError as exc:
                            logger.warning(
                                "branch rollout timed out after %s seconds",
                                self.branch_round_timeout,
                            )
                            for future, branch_id in future_to_idx.items():
                                if trajectories[branch_id] is not None:
                                    continue
                                if future.done():
                                    trajectories[branch_id] = self._future_trajectory(
                                        branch_id, future
                                    )
                                else:
                                    future.cancel()
                                    trajectories[branch_id] = (
                                        self._branch_exception_trajectory(
                                            branch_id, exc
                                        )
                                    )
                    finally:
                        pool.shutdown(wait=False, cancel_futures=True)

                    winner_idx = self._select_winner_with_retry(
                        instruction, trajectories
                    )
                    if not isinstance(winner_idx, int) or not (
                        0 <= winner_idx < len(trajectories)
                    ):
                        raise RuntimeError(
                            f"failed to select a winner trajectory: {winner_idx!r}"
                        )
                    master_agent = branches[winner_idx]
                    winner_handle = all_handles[winner_idx]
                    selected_trajectory = trajectories[winner_idx]
                    steps_used += round_depth

                finally:
                    # Persist all branches' trajectories before any cleanup
                    # destroys their VMs. We need to do this in `finally` so
                    # losers get recorded even if the selector raised.
                    if self.run_recorder is not None:
                        try:
                            self.run_recorder.record_round_trajectories(
                                round_index=_round + 1,
                                trajectories=trajectories,
                                winner_idx=winner_idx,
                                round_handles=[h.vm_id for h in all_handles],
                            )
                        except Exception:
                            logger.exception(
                                "run_recorder.record_round_trajectories failed"
                            )

                    if winner_idx is None:
                        self.vm_interface.shutdown_vms(all_handles)
                        winner_handle = None
                    else:
                        loser_handles = [
                            handle
                            for index, handle in enumerate(all_handles)
                            if index != winner_idx
                        ]
                        if loser_handles:
                            self.vm_interface.shutdown_vms(loser_handles)

                if selected_trajectory.is_done or selected_trajectory.is_failed:
                    break

        finally:
            if winner_handle is not None:
                self.vm_interface.shutdown_vms([winner_handle])

        return selected_trajectory

    def _validate_run_configuration(self):
        if self.n_branches < 1:
            raise ValueError("n_branches must be at least 1")
        if self.depth < 1:
            raise ValueError("depth must be at least 1")
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")

    def _future_trajectory(self, branch_id, future):
        try:
            return future.result()
        except Exception as exc:
            logger.warning("branch worker %s raised", branch_id, exc_info=True)
            return self._branch_exception_trajectory(branch_id, exc)

    def _set_branch_observation(self, branch, observation):
        grounding_agent = getattr(branch, "grounding_agent", None)
        if grounding_agent is not None:
            grounding_agent.obs = observation
