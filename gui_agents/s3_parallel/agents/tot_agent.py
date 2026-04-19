from typing import Iterable, List

from gui_agents.s3.core.mllm import LMMAgent
from gui_agents.s3.utils.common_utils import call_llm_formatted, split_thinking_response
from gui_agents.s3.utils.formatters import (
    INTEGER_ANSWER_FORMATTER,
    THOUGHTS_ANSWER_TAG_FORMATTER,
)
from gui_agents.s3_parallel.core.trajectory import Trajectory
from gui_agents.s3_parallel.memory.tot_prompts import TOT_SELECTOR_SYSTEM_PROMPT


class ToTAgent:
    def __init__(self, engine_params):
        self.selector_agent = LMMAgent(engine_params=engine_params)

    def select_trajectory(self, instruction: str, trajectories: List[Trajectory]) -> int:
        system_prompt = (
            TOT_SELECTOR_SYSTEM_PROMPT.replace(
                "<TASK_DESCRIPTION_INPUT>", instruction
            ).replace("<NUMBER OF TRAJECTORIES>", str(len(trajectories)))
        )
        self.selector_agent.messages = []
        self.selector_agent.add_system_prompt(system_prompt)

        for index, trajectory in enumerate(trajectories, start=1):
            self.selector_agent.add_message(
                text_content=self._format_trajectory_text(index, trajectory),
                image_content=self._trajectory_images(trajectory),
            )

        response = call_llm_formatted(
            self.selector_agent,
            [THOUGHTS_ANSWER_TAG_FORMATTER, INTEGER_ANSWER_FORMATTER],
        )
        first, second = split_thinking_response(response)
        answer = second if str(second).strip().isdigit() else first
        return int(str(answer).strip())

    def _trajectory_images(self, trajectory: Trajectory) -> List[bytes]:
        return [
            image
            for image in [trajectory.initial_screenshot, trajectory.final_screenshot]
            if image is not None
        ]

    def _format_trajectory_text(self, index: int, trajectory: Trajectory) -> str:
        step_lines = list(self._format_steps(trajectory))
        if not step_lines:
            step_lines = ["No actions were recorded."]

        status = "running"
        if trajectory.is_done:
            status = "done"
        elif trajectory.is_failed:
            status = "failed"

        return "\n".join(
            [
                f"Trajectory {index}",
                f"Branch ID: {trajectory.branch_id}",
                f"Status: {status}",
                "Steps:",
                *step_lines,
            ]
        )

    def _format_steps(self, trajectory: Trajectory) -> Iterable[str]:
        for step in trajectory.steps:
            reflection = step.reflection or ""
            yield (
                f"- Turn {step.turn_count}: action={step.action_code!r}; "
                f"plan={step.plan!r}; reflection={reflection!r}"
            )
