"""
Run N parallel rollouts of the same AgentS3 experiment across N Docker
containers. Each rollout runs the full experiment independently and writes
its own result directory.

Pre-requisites:
  - Docker daemon running.
  - The desktop image already pulled / built locally
    (default OSWORLD_DOCKER_IMAGE=webtop-kde:osworld).
  - run_local.py invokable with --provider_name docker (already supported).

Usage (from Agent-S/osworld_setup/s3/, via the OSWorld venv):

    python run_parallel_docker.py \\
        --num_parallel 4 \\
        --result_dir_prefix ./results \\
        --test_all_meta_path .../evaluation_examples/test_nogdrive.json \\
        --test_config_base_dir .../evaluation_examples \\
        --model gpt-4o --model_provider openai \\
        --ground_provider huggingface \\
        --ground_url http://localhost:8000/v1 \\
        --ground_model ui-tars \\
        --grounding_width 1920 --grounding_height 1080

This creates:
    ./results_0/   (rollout 0, container 0)
    ./results_1/   (rollout 1, container 1)
    ...

OSWORLD_DOCKER_IMAGE / PROXY_CONFIG_FILE / PYTHONPATH from the parent
environment are forwarded to every child rollout.
"""

import argparse
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

logging.basicConfig(
    level=logging.INFO,
    format="\x1b[1;36m[%(asctime)s %(levelname)s]\x1b[0m %(message)s",
)
logger = logging.getLogger("docker_parallel_runner")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_LOCAL = os.path.join(SCRIPT_DIR, "run_local.py")
DEFAULT_PLACEHOLDER_QCOW2 = "/tmp/osworld-placeholder.qcow2"
DEFAULT_DOCKER_IMAGE = "webtop-kde:osworld"
RAM_PER_CONTAINER_GB = 4  # matches DockerProvider.environment["RAM_SIZE"]


def config() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Launch N parallel rollouts of AgentS3 on N Docker containers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Parallelism
    p.add_argument(
        "--num_parallel",
        type=int,
        required=True,
        help="Number of concurrent rollouts / containers to launch.",
    )
    p.add_argument(
        "--path_to_vm",
        type=str,
        default=DEFAULT_PLACEHOLDER_QCOW2,
        help="Placeholder qcow2 path mounted read-only as /System.qcow2 inside each "
             "container. Ignored by the webtop image but required by run_local.py.",
    )

    # Result directories
    p.add_argument("--result_dir_prefix", type=str, default="./results")
    p.add_argument("--status_poll_sec", type=float, default=30.0)
    p.add_argument("--rollout_idle_timeout_sec", type=float, default=900.0)
    p.add_argument("--rollout_max_retries", type=int, default=1)

    # Tasks
    p.add_argument("--test_all_meta_path", type=str, required=True)
    p.add_argument("--test_config_base_dir", type=str, default="evaluation_examples")
    p.add_argument("--domain", type=str, default="all")

    # Environment
    p.add_argument("--headless", action="store_true", default=True,
                   help="Forwarded to run_local.py (default on for Docker).")
    p.add_argument("--no_headless", dest="headless", action="store_false")
    p.add_argument("--action_space", type=str, default="pyautogui")
    p.add_argument(
        "--observation_type",
        choices=["screenshot", "a11y_tree", "screenshot_a11y_tree", "som"],
        default="screenshot_a11y_tree",
    )
    p.add_argument("--screen_width", type=int, default=1024)
    p.add_argument("--screen_height", type=int, default=768)
    p.add_argument("--sleep_after_execution", type=float, default=3.0)
    p.add_argument("--max_steps", type=int, default=15)
    p.add_argument("--max_trajectory_length", type=int, default=3)

    # Main model
    p.add_argument("--model", type=str, default="gpt-4o")
    p.add_argument("--model_provider", type=str, default="openai")
    p.add_argument("--model_url", type=str, default="")
    p.add_argument("--model_api_key", type=str, default="")
    p.add_argument("--model_temperature", type=float, default=None)

    # Memory / latency profiling — same defaults as run_parallel.py
    p.add_argument("--enable_memory_profiling", dest="enable_memory_profiling",
                   action="store_true", default=True)
    p.add_argument("--disable_memory_profiling", dest="enable_memory_profiling",
                   action="store_false")
    p.add_argument("--memory_sample_interval_sec", type=float, default=5.0)
    p.add_argument("--memory_file_name", type=str, default="memory_metrics.json")
    p.add_argument("--run_memory_file_name", type=str, default="run_memory_summary.json")
    p.add_argument("--memory_subdir", type=str, default="memory")

    p.add_argument("--enable_latency_profiling", dest="enable_latency_profiling",
                   action="store_true", default=True)
    p.add_argument("--disable_latency_profiling", dest="enable_latency_profiling",
                   action="store_false")
    p.add_argument("--latency_file_name", type=str, default="latency_metrics.json")
    p.add_argument("--run_latency_file_name", type=str, default="run_latency_summary.json")
    p.add_argument("--latency_subdir", type=str, default="latency")

    # Grounding model
    p.add_argument("--ground_provider", type=str, required=True)
    p.add_argument("--ground_url", type=str, required=True)
    p.add_argument("--ground_api_key", type=str, default="")
    p.add_argument("--ground_model", type=str, required=True)
    p.add_argument("--grounding_width", type=int, required=True)
    p.add_argument("--grounding_height", type=int, required=True)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def worker_label(idx: int) -> str:
    return f"worker_{idx}"


def build_cmd(idx: int, result_dir: str, args: argparse.Namespace) -> list:
    """Build the run_local.py invocation for one Docker rollout."""
    cmd = [
        sys.executable, RUN_LOCAL,
        "--provider_name", "docker",
        "--path_to_vm", args.path_to_vm,
        "--test_all_meta_path", args.test_all_meta_path,
        "--test_config_base_dir", args.test_config_base_dir,
        "--result_dir", result_dir,
        "--action_space", args.action_space,
        "--observation_type", args.observation_type,
        "--screen_width", str(args.screen_width),
        "--screen_height", str(args.screen_height),
        "--sleep_after_execution", str(args.sleep_after_execution),
        "--max_steps", str(args.max_steps),
        "--max_trajectory_length", str(args.max_trajectory_length),
        "--model", args.model,
        "--model_provider", args.model_provider,
        "--ground_provider", args.ground_provider,
        "--ground_url", args.ground_url,
        "--ground_model", args.ground_model,
        "--grounding_width", str(args.grounding_width),
        "--grounding_height", str(args.grounding_height),
    ]
    if args.model_url:
        cmd += ["--model_url", args.model_url]
    if args.model_api_key:
        cmd += ["--model_api_key", args.model_api_key]
    if args.model_temperature is not None:
        cmd += ["--model_temperature", str(args.model_temperature)]
    if args.ground_api_key:
        cmd += ["--ground_api_key", args.ground_api_key]
    if args.headless:
        cmd.append("--headless")
    if args.domain != "all":
        cmd += ["--domain", args.domain]
    if args.enable_memory_profiling:
        cmd.append("--enable_memory_profiling")
        cmd += ["--memory_sample_interval_sec", str(args.memory_sample_interval_sec)]
        cmd += ["--memory_file_name", args.memory_file_name]
        cmd += ["--run_memory_file_name", args.run_memory_file_name]
        cmd += ["--memory_subdir", args.memory_subdir]
    if args.enable_latency_profiling:
        cmd.append("--enable_latency_profiling")
        cmd += ["--latency_file_name", args.latency_file_name]
        cmd += ["--run_latency_file_name", args.run_latency_file_name]
        cmd += ["--latency_subdir", args.latency_subdir]
    return cmd


def child_env(parent_env: dict | None = None) -> dict:
    """Build the env dict passed to each rollout subprocess.

    Forwards OSWORLD_* and PROXY_CONFIG_FILE explicitly, with a default Docker
    image so rollouts don't silently fall back to the upstream image.
    """
    base = dict(parent_env if parent_env is not None else os.environ)
    base.setdefault("OSWORLD_DOCKER_IMAGE", DEFAULT_DOCKER_IMAGE)
    return base


def read_score(result_dir: str, action_space: str, obs_type: str, model: str) -> tuple:
    """Return (completed_tasks, total_score) from a result directory."""
    target = os.path.join(result_dir, action_space, obs_type, model)
    if not os.path.exists(target):
        return 0, 0.0
    scores = []
    for domain in os.listdir(target):
        domain_path = os.path.join(target, domain)
        if not os.path.isdir(domain_path):
            continue
        for eid in os.listdir(domain_path):
            result_file = os.path.join(domain_path, eid, "result.txt")
            if os.path.exists(result_file):
                try:
                    with open(result_file) as fh:
                        scores.append(float(fh.read().strip()))
                except Exception:
                    scores.append(0.0)
    return len(scores), sum(scores)


def read_rollout_progress(result_dir: str) -> dict | None:
    progress_path = os.path.join(result_dir, ".rollout_progress.json")
    if not os.path.exists(progress_path):
        return None
    try:
        with open(progress_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            return payload
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _format_age_seconds(updated_at_iso: str | None) -> str:
    if not updated_at_iso:
        return "?"
    try:
        dt = datetime.fromisoformat(updated_at_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())
        return f"{age:.0f}s"
    except ValueError:
        return "?"


def _parse_updated_at(updated_at_iso: str | None) -> float | None:
    if not updated_at_iso:
        return None
    try:
        dt = datetime.fromisoformat(updated_at_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def format_progress_line(rollout_idx: int, progress: dict | None) -> str:
    label = worker_label(rollout_idx)
    if not progress:
        return f"  [{rollout_idx}] {label:<12} | initializing"

    def _fmt_pair(left, right) -> str:
        left_s = str(left) if left is not None else "?"
        right_s = str(right) if right is not None else "?"
        return f"{left_s}/{right_s}"

    task_part = _fmt_pair(progress.get("task_index"), progress.get("task_total"))
    step_part = _fmt_pair(progress.get("step_index"), progress.get("step_total"))
    domain = progress.get("domain") or "-"
    example_id = progress.get("example_id") or "-"
    state = progress.get("state") or "running"
    age = _format_age_seconds(progress.get("updated_at"))
    return (
        f"  [{rollout_idx}] {label:<12} | task {task_part:<9} | step {step_part:<9} "
        f"| {domain}/{example_id} | {state} | {age}"
    )


def main() -> None:
    args = config()
    raise NotImplementedError("Filled in by Task 4")


if __name__ == "__main__":
    main()
