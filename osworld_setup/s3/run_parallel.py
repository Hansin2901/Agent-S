"""
Run N parallel rollouts of the same AgentS3 experiment across N VMware VMs.
Each VM runs the full experiment independently, producing its own result directory.
Results are then combined with generate_facts.py + run_judge.py (BBON).

Pre-requisites:
  - N VMware VMs already set up with an 'init_state' snapshot (see setup_vms.py).

Usage (from Agent-S/osworld_setup/s3/):

    python run_parallel.py \\
        --vm_paths /path/Ubuntu0.vmx,/path/Ubuntu1.vmx,...  \\
        --result_dir_prefix ./results \\
        --test_all_meta_path evaluation_examples/test_nogdrive.json \\
        --model gpt-4o \\
        --model_provider openai \\
        --ground_provider huggingface \\
        --ground_url http://localhost:8000/v1 \\
        --ground_model ui-tars \\
        --grounding_width 1920 \\
        --grounding_height 1080

This creates:
    ./results_0/   (rollout 0 on Ubuntu0.vmx)
    ./results_1/   (rollout 1 on Ubuntu1.vmx)
    ...

Then run BBON:
    python bbon/generate_facts.py --results-dirs results_0/... results_1/... --model gpt-4o ...
    python bbon/run_judge.py      --results-dirs results_0/... results_1/... ...
"""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

logging.basicConfig(
    level=logging.INFO,
    format="\x1b[1;33m[%(asctime)s %(levelname)s]\x1b[0m %(message)s",
)
logger = logging.getLogger("parallel_runner")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_LOCAL = os.path.join(SCRIPT_DIR, "run_local.py")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def config() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Launch N parallel rollouts of AgentS3 on N VMware VMs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # VM paths
    vm_group = p.add_mutually_exclusive_group(required=True)
    vm_group.add_argument(
        "--vm_paths",
        type=str,
        help="Comma-separated VMX paths, one per rollout. "
             "Example: /vms/Ubuntu0/Ubuntu0.vmx,/vms/Ubuntu1/Ubuntu1.vmx",
    )
    vm_group.add_argument(
        "--vm_paths_file",
        type=str,
        help="Text file listing one VMX path per line.",
    )

    # Result directories
    p.add_argument(
        "--result_dir_prefix",
        type=str,
        default="./results",
        help="Prefix for per-rollout result directories. "
             "Rollout i writes to <prefix>_<i>/. "
             "Example: --result_dir_prefix ./results → ./results_0, ./results_1, ...",
    )
    p.add_argument(
        "--status_poll_sec",
        type=float,
        default=30.0,
        help="Polling interval in seconds for consolidated per-VM progress display.",
    )
    p.add_argument(
        "--rollout_idle_timeout_sec",
        type=float,
        default=900.0,
        help="Kill a rollout process if no progress heartbeat is observed for this many seconds. Set <= 0 to disable.",
    )
    p.add_argument(
        "--rollout_max_retries",
        type=int,
        default=1,
        help="Number of automatic relaunch attempts per rollout after stall timeout or non-zero exit.",
    )

    # Tasks
    p.add_argument("--test_all_meta_path", type=str, default="evaluation_examples/test_nogdrive.json")
    p.add_argument("--test_config_base_dir", type=str, default="evaluation_examples")
    p.add_argument("--domain", type=str, default="all")

    # Environment
    p.add_argument("--headless", action="store_true")
    p.add_argument("--action_space", type=str, default="pyautogui")
    p.add_argument(
        "--observation_type",
        choices=["screenshot", "a11y_tree", "screenshot_a11y_tree", "som"],
        default="screenshot",
    )
    p.add_argument("--screen_width", type=int, default=1920)
    p.add_argument("--screen_height", type=int, default=1080)
    p.add_argument("--sleep_after_execution", type=float, default=3.0)
    p.add_argument("--max_steps", type=int, default=15)
    p.add_argument("--max_trajectory_length", type=int, default=3)

    # Main model
    p.add_argument("--model", type=str, default="gpt-4o")
    p.add_argument("--model_provider", type=str, default="openai")
    p.add_argument("--model_url", type=str, default="")
    p.add_argument("--model_api_key", type=str, default="")
    p.add_argument("--model_temperature", type=float, default=None)

    # Optional host-side VM memory profiling (enabled by default)
    p.add_argument(
        "--enable_memory_profiling",
        dest="enable_memory_profiling",
        action="store_true",
        default=True,
        help="Enable host-side VMware memory profiling outputs in each rollout (default: enabled)",
    )
    p.add_argument(
        "--disable_memory_profiling",
        dest="enable_memory_profiling",
        action="store_false",
        help="Disable host-side VMware memory profiling outputs in each rollout",
    )
    p.add_argument(
        "--memory_sample_interval_sec",
        type=float,
        default=5.0,
        help="Sampling interval in seconds for memory profiling",
    )
    p.add_argument(
        "--memory_file_name",
        type=str,
        default="memory_metrics.json",
        help="Per-task memory metrics file name",
    )
    p.add_argument(
        "--run_memory_file_name",
        type=str,
        default="run_memory_summary.json",
        help="Run-level memory summary file name",
    )
    p.add_argument(
        "--memory_subdir",
        type=str,
        default="memory",
        help="Subdirectory under result_dir used for memory artifacts",
    )

    # Optional latency profiling (enabled by default)
    p.add_argument(
        "--enable_latency_profiling",
        dest="enable_latency_profiling",
        action="store_true",
        default=True,
        help="Enable local latency profiling outputs in each rollout (default: enabled)",
    )
    p.add_argument(
        "--disable_latency_profiling",
        dest="enable_latency_profiling",
        action="store_false",
        help="Disable local latency profiling outputs in each rollout",
    )
    p.add_argument(
        "--latency_file_name",
        type=str,
        default="latency_metrics.json",
        help="Per-task latency metrics file name",
    )
    p.add_argument(
        "--run_latency_file_name",
        type=str,
        default="run_latency_summary.json",
        help="Run-level latency summary file name",
    )
    p.add_argument(
        "--latency_subdir",
        type=str,
        default="latency",
        help="Subdirectory under result_dir used for latency artifacts",
    )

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

def load_vm_paths(args: argparse.Namespace) -> list:
    if args.vm_paths:
        paths = [p.strip() for p in args.vm_paths.split(",") if p.strip()]
    else:
        with open(args.vm_paths_file, "r") as f:
            paths = [line.strip() for line in f if line.strip()]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        for m in missing:
            logger.error(f"VMX not found: {m}")
        sys.exit(1)
    return paths


def build_cmd(vm_path: str, result_dir: str, args: argparse.Namespace) -> list:
    """Build the run_local.py invocation for one rollout."""
    cmd = [
        sys.executable, RUN_LOCAL,
        "--path_to_vm", vm_path,
        "--provider_name", "vmware",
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
                    scores.append(float(open(result_file).read().strip()))
                except Exception:
                    scores.append(0.0)
    return len(scores), sum(scores)


def read_rollout_progress(result_dir: str) -> dict | None:
    """Read one rollout progress payload if present and valid."""
    progress_path = os.path.join(result_dir, ".rollout_progress.json")
    if not os.path.exists(progress_path):
        return None

    try:
        with open(progress_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            return payload
    except (OSError, json.JSONDecodeError):
        # The file may be missing or mid-write; skip this cycle.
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


def format_progress_line(rollout_idx: int, vm_path: str, progress: dict | None) -> str:
    vm_name = os.path.basename(os.path.dirname(vm_path)) or f"vm_{rollout_idx}"
    if not progress:
        return f"  [{rollout_idx}] {vm_name:<12} | initializing"

    task_idx = progress.get("task_index")
    task_total = progress.get("task_total")
    step_idx = progress.get("step_index")
    step_total = progress.get("step_total")
    domain = progress.get("domain") or "-"
    example_id = progress.get("example_id") or "-"
    state = progress.get("state") or "running"
    age = _format_age_seconds(progress.get("updated_at"))

    def _fmt_pair(left, right) -> str:
        left_s = str(left) if left is not None else "?"
        right_s = str(right) if right is not None else "?"
        return f"{left_s}/{right_s}"

    task_part = _fmt_pair(task_idx, task_total)
    step_part = _fmt_pair(step_idx, step_total)
    return (
        f"  [{rollout_idx}] {vm_name:<12} | task {task_part:<9} | step {step_part:<9} "
        f"| {domain}/{example_id} | {state} | {age}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = config()

    vm_paths = load_vm_paths(args)
    n = len(vm_paths)
    logger.info(f"Launching {n} rollouts across {n} VMware VMs")

    # Determine per-rollout result directories
    result_dirs = [f"{args.result_dir_prefix}_{i}" for i in range(n)]
    for rd in result_dirs:
        os.makedirs(rd, exist_ok=True)

    # Log summary
    log_root = os.path.join(args.result_dir_prefix + "_logs")
    os.makedirs(log_root, exist_ok=True)

    logger.info("Rollout plan:")
    for i, (vp, rd) in enumerate(zip(vm_paths, result_dirs)):
        logger.info(f"  [{i}] {os.path.basename(os.path.dirname(vp))} → {rd}")

    # Save run config
    config_path = os.path.join(log_root, "run_config.json")
    with open(config_path, "w") as f:
        json.dump({"vm_paths": vm_paths, "result_dirs": result_dirs, **vars(args)}, f, indent=2)
    logger.info(f"Config saved to {config_path}")

    # Launch all subprocesses
    active = [None] * n  # index-aligned: (rollout_idx, vm_path, result_dir, proc, log_fh)
    launched_at = {}  # rollout_idx -> epoch seconds
    last_progress_at = {}  # rollout_idx -> epoch seconds
    retry_counts = {}  # rollout_idx -> retry count already used

    def _start_rollout(i: int, vm_path: str, result_dir: str, retry_idx: int):
        progress_file = os.path.join(result_dir, ".rollout_progress.json")
        progress_tmp_file = progress_file + ".tmp"
        for stale_path in (progress_file, progress_tmp_file):
            if os.path.exists(stale_path):
                try:
                    os.remove(stale_path)
                except OSError:
                    pass

        cmd = build_cmd(vm_path, result_dir, args)
        log_suffix = "" if retry_idx == 0 else f"_retry{retry_idx}"
        log_file = os.path.join(log_root, f"rollout_{i}{log_suffix}.log")
        log_fh = open(log_file, "w")
        proc = subprocess.Popen(cmd, cwd=SCRIPT_DIR, stdout=log_fh, stderr=subprocess.STDOUT)
        launched_at[i] = time.time()
        last_progress_at[i] = None
        logger.info(
            "Started rollout %s (attempt %s, PID %s) — log: %s",
            i,
            retry_idx + 1,
            proc.pid,
            log_file,
        )
        return (i, vm_path, result_dir, proc, log_fh)

    for i, (vm_path, result_dir) in enumerate(zip(vm_paths, result_dirs)):
        retry_counts[i] = 0
        active[i] = _start_rollout(i, vm_path, result_dir, retry_counts[i])

    # Graceful shutdown on Ctrl+C
    def _shutdown(signum, frame):
        logger.warning("Interrupt received — terminating all rollouts...")
        for _, _, _, proc, lf in active:
            if proc.poll() is None:
                proc.terminate()
            lf.close()
        sys.exit(1)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # Wait with periodic status updates
    start = time.time()
    finished_indices = set()

    while len(finished_indices) < len(active):
        time.sleep(max(args.status_poll_sec, 1.0))
        now_ts = time.time()

        logger.info("Live rollout status:")
        for i, vm_path, result_dir, proc, _ in active:
            if i in finished_indices:
                continue
            progress = read_rollout_progress(result_dir)
            if progress:
                parsed = _parse_updated_at(progress.get("updated_at"))
                if parsed is not None:
                    last_progress_at[i] = parsed
            logger.info(format_progress_line(i, vm_path, progress))

        # Watchdog: ensure one hung rollout cannot block the whole run forever.
        if args.rollout_idle_timeout_sec > 0:
            for i, vm_path, result_dir, proc, log_fh in active:
                if i in finished_indices:
                    continue
                if proc.poll() is not None:
                    continue
                last_seen = last_progress_at.get(i) or launched_at.get(i, now_ts)
                idle_sec = now_ts - last_seen
                if idle_sec <= args.rollout_idle_timeout_sec:
                    continue
                logger.error(
                    "Rollout %s appears stalled for %.0fs (limit %.0fs) — terminating.",
                    i,
                    idle_sec,
                    args.rollout_idle_timeout_sec,
                )
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    logger.error("Rollout %s did not exit after terminate; sending kill.", i)
                    proc.kill()
                    proc.wait(timeout=5)
                log_fh.close()
                if retry_counts[i] < args.rollout_max_retries:
                    retry_counts[i] += 1
                    logger.warning(
                        "Retrying rollout %s after stall timeout (%s/%s retries used).",
                        i,
                        retry_counts[i],
                        args.rollout_max_retries,
                    )
                    active[i] = _start_rollout(i, vm_path, result_dir, retry_counts[i])
                    continue

                finished_indices.add(i)
                completed, score = read_score(result_dir, args.action_space, args.observation_type, args.model)
                rc = proc.poll()
                status = "stalled-timeout" if rc is None else f"stalled-timeout rc={rc}"
                rate = score / completed * 100 if completed else 0
                logger.info(
                    f"Rollout {i} done ({status}) — {completed} tasks, "
                    f"score {rate:.1f}% — {result_dir}"
                )

        for i, vm_path, result_dir, proc, log_fh in active:
            if i in finished_indices:
                continue
            rc = proc.poll()
            if rc is not None:
                log_fh.close()
                if rc != 0 and retry_counts[i] < args.rollout_max_retries:
                    retry_counts[i] += 1
                    logger.warning(
                        "Retrying rollout %s after non-zero exit rc=%s (%s/%s retries used).",
                        i,
                        rc,
                        retry_counts[i],
                        args.rollout_max_retries,
                    )
                    active[i] = _start_rollout(i, vm_path, result_dir, retry_counts[i])
                    continue

                finished_indices.add(i)
                completed, score = read_score(result_dir, args.action_space, args.observation_type, args.model)
                status = "OK" if rc == 0 else f"rc={rc}"
                rate = score / completed * 100 if completed else 0
                logger.info(
                    f"Rollout {i} done ({status}) — {completed} tasks, "
                    f"score {rate:.1f}% — {result_dir}"
                )

        still_running = len(active) - len(finished_indices)
        if still_running > 0:
            elapsed = (time.time() - start) / 60
            logger.info(f"{still_running} rollout(s) still running — {elapsed:.1f} min elapsed")

    elapsed = (time.time() - start) / 60
    logger.info(f"\nAll {n} rollouts finished in {elapsed:.1f} minutes.")

    # Print per-rollout summary
    logger.info("\nPer-rollout results:")
    for i, (_, _, result_dir, _, _) in enumerate(active):
        completed, score = read_score(result_dir, args.action_space, args.observation_type, args.model)
        rate = score / completed * 100 if completed else 0
        logger.info(f"  Rollout {i}: {completed} tasks, {rate:.1f}% success — {result_dir}")

    # Print BBON next step
    model_subdirs = " \\\n    ".join(
        f"{rd}/{args.action_space}/{args.observation_type}/{args.model}"
        for rd in result_dirs
    )
    logger.info(
        f"\nNext step — generate BBON facts:\n\n"
        f"  python bbon/generate_facts.py \\\n"
        f"    --results-dirs \\\n    {model_subdirs} \\\n"
        f"    --model {args.model} --engine-type {args.model_provider} --temperature 1.0\n"
    )


if __name__ == "__main__":
    main()
