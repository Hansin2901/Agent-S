import platform as platform_module
from copy import deepcopy
from typing import Callable, Dict, Optional

from gui_agents.s3.agents.agent_s import AgentS3


class BranchAgent(AgentS3):
    def __init__(
        self,
        worker_engine_params: Dict,
        grounding_agent_factory: Callable,
        grounding_agent_factory_kwargs: Optional[Dict] = None,
        platform: Optional[str] = None,
        max_trajectory_length: int = 8,
        enable_reflection: bool = True,
    ):
        platform = platform or platform_module.system().lower()
        grounding_agent_kwargs = deepcopy(grounding_agent_factory_kwargs or {})
        grounding_agent = grounding_agent_factory(**grounding_agent_kwargs)

        super().__init__(
            worker_engine_params=worker_engine_params,
            grounding_agent=grounding_agent,
            platform=platform,
            max_trajectory_length=max_trajectory_length,
            enable_reflection=enable_reflection,
        )

        self._clone_init = {
            "worker_engine_params": deepcopy(worker_engine_params),
            "grounding_agent_factory": grounding_agent_factory,
            "grounding_agent_factory_kwargs": grounding_agent_kwargs,
            "platform": platform,
            "max_trajectory_length": max_trajectory_length,
            "enable_reflection": enable_reflection,
        }
        self.branch_id = None

    def clone(self) -> "BranchAgent":
        clone_init = deepcopy(self._clone_init)
        cloned = BranchAgent(**clone_init)

        cloned.executor.generator_agent.messages = deepcopy(
            self.executor.generator_agent.messages
        )
        cloned.executor.generator_agent.system_prompt = deepcopy(
            self.executor.generator_agent.system_prompt
        )
        cloned.executor.reflection_agent.messages = deepcopy(
            self.executor.reflection_agent.messages
        )
        cloned.executor.reflection_agent.system_prompt = deepcopy(
            self.executor.reflection_agent.system_prompt
        )
        cloned.executor.turn_count = self.executor.turn_count
        cloned.executor.worker_history = deepcopy(self.executor.worker_history)
        cloned.executor.reflections = deepcopy(self.executor.reflections)
        cloned.executor.screenshot_inputs = deepcopy(self.executor.screenshot_inputs)
        cloned.executor.cost_this_turn = self.executor.cost_this_turn
        cloned.executor.max_trajectory_length = self.executor.max_trajectory_length
        cloned.executor.enable_reflection = self.executor.enable_reflection
        cloned.executor.temperature = self.executor.temperature
        cloned.executor.use_thinking = self.executor.use_thinking

        cloned.grounding_agent.notes = deepcopy(self.grounding_agent.notes)
        cloned.grounding_agent.current_task_instruction = deepcopy(
            self.grounding_agent.current_task_instruction
        )

        cloned.grounding_agent.env = None
        cloned.grounding_agent.obs = None
        cloned.grounding_agent.last_code_agent_result = None

        self._validate_clone_isolated(cloned)

        return cloned

    def _validate_clone_isolated(self, cloned: "BranchAgent") -> None:
        checks = [
            (cloned is not self, "agent object"),
            (cloned.executor is not self.executor, "executor"),
            (cloned.grounding_agent is not self.grounding_agent, "grounding agent"),
            (
                cloned.executor.generator_agent.messages
                is not self.executor.generator_agent.messages,
                "generator messages",
            ),
        ]
        for is_isolated, label in checks:
            if not is_isolated:
                raise RuntimeError(f"BranchAgent clone isolation failed: {label}")
