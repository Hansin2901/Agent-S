import logging
from typing import Iterable, List

from gui_agents.s3.core.mllm import LMMAgent
from gui_agents.s3.utils.common_utils import (
    call_llm_formatted,
    split_thinking_response,
)
from gui_agents.s3.utils.formatters import (
    INTEGER_ANSWER_FORMATTER,
    THOUGHTS_ANSWER_TAG_FORMATTER,
)
from gui_agents.s3_parallel.core.trajectory import Trajectory
from gui_agents.s3_parallel.memory.tot_prompts import TOT_SELECTOR_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class ToTAgent:
    def __init__(self, engine_params):
        self.selector_agent = LMMAgent(engine_params=engine_params)

    def select_trajectory(
        self, instruction: str, trajectories: List[Trajectory]
    ) -> int:
        if not trajectories:
            raise ValueError("trajectories must not be empty")

        system_prompt = TOT_SELECTOR_SYSTEM_PROMPT.replace(
            "<TASK_DESCRIPTION_INPUT>", instruction
        ).replace("<NUMBER OF TRAJECTORIES>", str(len(trajectories)))
        self.selector_agent.reset()
        self.selector_agent.add_system_prompt(system_prompt)

        for index, trajectory in enumerate(trajectories, start=1):
            self.selector_agent.add_message(
                text_content=self._format_trajectory_text(index, trajectory),
                image_content=self._trajectory_images(trajectory),
                role="user",
            )

        response = call_llm_formatted(
            self.selector_agent,
            [THOUGHTS_ANSWER_TAG_FORMATTER, INTEGER_ANSWER_FORMATTER],
        )
        # The selector model is required to wrap its reasoning in <thoughts>
        # tags (see VLM_EVALUATOR_PROMPT_COMPARATIVE_BASELINE). The integer
        # parser below ignores it, but we log the reasoning so post-hoc
        # visualizations can show why the selector made its call.
        _answer, thoughts = split_thinking_response(response)
        if thoughts:
            # Single-line for log-grep friendliness; replace newlines with \n.
            logger.info(
                "TOT_SELECTOR_THOUGHTS n=%d picked=%s thoughts=%s",
                len(trajectories),
                _answer,
                thoughts.replace("\n", " \\n "),
            )
        return self._parse_selected_index(response, len(trajectories))

    def _parse_selected_index(self, response: str, n_trajectories: int) -> int:
        # split_thinking_response returns (answer, thoughts); prefer the answer tag
        # when both fields contain parseable integers.
        answer, thoughts = split_thinking_response(response)
        for raw_candidate in (answer, thoughts):
            candidate = str(raw_candidate).strip()
            if not candidate.isdigit():
                continue

            selected = int(candidate)
            if not 1 <= selected <= n_trajectories:
                logger.warning(
                    "Selector returned out-of-range index %s for %s trajectories",
                    selected,
                    n_trajectories,
                )
            return selected

        raise ValueError(
            f"Selector response did not contain a valid trajectory index: {response!r}"
        )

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
        if trajectory.is_failed:
            status = "failed"
        elif trajectory.is_done:
            status = "done"

        return "\n".join(
            [
                f"Trajectory {index}",
                f"Branch ID: {trajectory.branch_id}",
                f"Status: {status}",
                f"Initial screenshot: {'attached' if trajectory.initial_screenshot is not None else 'missing'}",
                f"Final screenshot: {'attached' if trajectory.final_screenshot is not None else 'missing'}",
                "Screenshots are passed to the selector in initial-then-final order.",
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
