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


def main() -> None:
    args = config()
    raise NotImplementedError("Filled in by Task 4")


if __name__ == "__main__":
    main()
