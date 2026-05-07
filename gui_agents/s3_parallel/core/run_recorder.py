"""Persist per-round per-branch trajectories from a ParallelOrchestrator run.

The orchestrator builds N trajectories per round (one per branch) and
discards the losers after the selector picks a winner. This recorder
captures every branch's trajectory before that — screenshots, plans,
actions, reflections, and the selector's verdict — and writes them to
disk in a layout that's easy to grep and to plot.

Layout under `result_dir/`:

    rounds/
      round_01/
        manifest.json              # per-branch metadata for this round
        branch_0_winner/
          screenshot_initial.png
          step_1_screenshot.png
          step_1_plan.txt
          step_1_reflection.txt
          step_1_action.txt
          screenshot_final.png
          traj.jsonl               # one JSON object per turn
        branch_1_loser/
          ...

The `RunRecorder` API is intentionally narrow so the orchestrator only
needs to call three methods: `record_round_trajectories(...)` after
collecting all branch trajectories, optionally `record_selector_verdict(...)`
after the ToT selector decides, and `finalize()` at the end of the run.

If `result_dir` is None or unwritable, every method becomes a no-op so
existing call sites that don't pass a recorder keep working unchanged.
"""
from __future__ import annotations

import json
import logging
import os
from typing import List, Optional

from gui_agents.s3_parallel.core.trajectory import Trajectory

logger = logging.getLogger(__name__)


class RunRecorder:
    def __init__(self, result_dir: Optional[str]):
        self.result_dir = result_dir
        self._enabled = False
        if not result_dir:
            return
        try:
            os.makedirs(result_dir, exist_ok=True)
            os.makedirs(os.path.join(result_dir, "rounds"), exist_ok=True)
            self._enabled = True
        except OSError as e:
            logger.warning("RunRecorder disabled — could not create %s: %s",
                           result_dir, e)

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ---- public API -------------------------------------------------------

    def record_round_trajectories(
        self,
        round_index: int,
        trajectories: List[Trajectory],
        winner_idx: Optional[int],
        round_handles: Optional[List[str]] = None,
    ) -> None:
        """Write all branches' trajectories to disk for this round.

        round_index is 1-based to match the rest of the runner output.
        winner_idx is the index in `trajectories` (0-based); None if the
        selector failed.
        round_handles is an optional list of vm_id strings (same length
        as trajectories) so the manifest can name the underlying VMs.
        """
        if not self._enabled:
            return
        round_dir = os.path.join(self.result_dir, "rounds", f"round_{round_index:02d}")
        try:
            os.makedirs(round_dir, exist_ok=True)
        except OSError as e:
            logger.warning("RunRecorder: could not create %s: %s", round_dir, e)
            return

        manifest = {
            "round_index": round_index,
            "n_branches": len(trajectories),
            "winner_idx": winner_idx,
            "branches": [],
        }
        for i, traj in enumerate(trajectories):
            verdict = (
                "winner" if winner_idx == i
                else "loser" if winner_idx is not None
                else "unknown"
            )
            branch_dir = os.path.join(round_dir, f"branch_{i}_{verdict}")
            try:
                os.makedirs(branch_dir, exist_ok=True)
            except OSError as e:
                logger.warning("RunRecorder: could not create %s: %s", branch_dir, e)
                continue
            self._write_branch(branch_dir, traj)
            handle = round_handles[i] if round_handles and i < len(round_handles) else None
            manifest["branches"].append({
                "branch_id": i,
                "verdict": verdict,
                "vm_id": handle,
                "n_steps": len(traj.steps) if traj is not None else 0,
                "is_done": getattr(traj, "is_done", False),
                "is_failed": getattr(traj, "is_failed", False),
                "branch_dir": os.path.relpath(branch_dir, self.result_dir),
            })
        manifest_path = os.path.join(round_dir, "manifest.json")
        try:
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
        except OSError as e:
            logger.warning("RunRecorder: could not write %s: %s", manifest_path, e)

    def record_selector_verdict(
        self,
        round_index: int,
        winner_idx: int,
        thoughts: str,
    ) -> None:
        """Save the selector's reasoning as a sibling to the round manifest."""
        if not self._enabled:
            return
        round_dir = os.path.join(self.result_dir, "rounds", f"round_{round_index:02d}")
        path = os.path.join(round_dir, "selector_thoughts.txt")
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"winner_idx: {winner_idx}\n\n")
                f.write(thoughts or "")
        except OSError as e:
            logger.warning("RunRecorder: could not write %s: %s", path, e)

    def finalize(self) -> None:
        """Currently a no-op; reserved for future end-of-run aggregations."""
        return

    # ---- internals --------------------------------------------------------

    def _write_branch(self, branch_dir: str, traj: Optional[Trajectory]) -> None:
        if traj is None:
            return

        if traj.initial_screenshot:
            self._write_bytes(os.path.join(branch_dir, "screenshot_initial.png"),
                              traj.initial_screenshot)

        traj_jsonl = os.path.join(branch_dir, "traj.jsonl")
        try:
            with open(traj_jsonl, "w", encoding="utf-8") as f:
                for step in traj.steps:
                    n = step.turn_count
                    if step.screenshot:
                        self._write_bytes(
                            os.path.join(branch_dir, f"step_{n}_screenshot.png"),
                            step.screenshot,
                        )
                    if step.plan:
                        self._write_text(
                            os.path.join(branch_dir, f"step_{n}_plan.txt"),
                            step.plan,
                        )
                    if step.reflection:
                        self._write_text(
                            os.path.join(branch_dir, f"step_{n}_reflection.txt"),
                            step.reflection,
                        )
                    if step.action_code:
                        self._write_text(
                            os.path.join(branch_dir, f"step_{n}_action.txt"),
                            step.action_code,
                        )
                    f.write(json.dumps({
                        "turn": n,
                        "action": step.action_code,
                        "plan": step.plan,
                        "reflection": step.reflection,
                        "screenshot_file": (
                            f"step_{n}_screenshot.png" if step.screenshot else None
                        ),
                    }, ensure_ascii=False))
                    f.write("\n")
        except OSError as e:
            logger.warning("RunRecorder: could not write %s: %s", traj_jsonl, e)

        if traj.final_screenshot:
            self._write_bytes(os.path.join(branch_dir, "screenshot_final.png"),
                              traj.final_screenshot)

    @staticmethod
    def _write_bytes(path: str, data: bytes) -> None:
        try:
            with open(path, "wb") as f:
                f.write(data)
        except OSError as e:
            logger.warning("RunRecorder: could not write %s: %s", path, e)

    @staticmethod
    def _write_text(path: str, data: str) -> None:
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(data)
        except OSError as e:
            logger.warning("RunRecorder: could not write %s: %s", path, e)
