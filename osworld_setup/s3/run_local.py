"""Script to run end-to-end evaluation on the benchmark.
Utils and basic architecture credit to https://github.com/web-arena-x/webarena/blob/main/run.py.
"""

import argparse
import datetime
import json
import logging
import os
import sys
import threading
import time

from tqdm import tqdm

import lib_run_single
from desktop_env.desktop_env import DesktopEnv
from gui_agents.s3.agents.agent_s import AgentS3
from gui_agents.s3.agents.grounding import OSWorldACI

from dotenv import load_dotenv

load_dotenv()

# Almost deprecated since it's not multi-env, use run_multienv_*.py instead

#  Logger Configs {{{ #
logger = logging.getLogger()
logger.setLevel(logging.DEBUG)

datetime_str: str = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")

file_handler = logging.FileHandler(
    os.path.join("logs", "normal-{:}.log".format(datetime_str)), encoding="utf-8"
)
debug_handler = logging.FileHandler(
    os.path.join("logs", "debug-{:}.log".format(datetime_str)), encoding="utf-8"
)
stdout_handler = logging.StreamHandler(sys.stdout)
sdebug_handler = logging.FileHandler(
    os.path.join("logs", "sdebug-{:}.log".format(datetime_str)), encoding="utf-8"
)

file_handler.setLevel(logging.INFO)
debug_handler.setLevel(logging.DEBUG)
stdout_handler.setLevel(logging.INFO)
sdebug_handler.setLevel(logging.DEBUG)

formatter = logging.Formatter(
    fmt="\x1b[1;33m[%(asctime)s \x1b[31m%(levelname)s \x1b[32m%(module)s/%(lineno)d-%(processName)s\x1b[1;33m] \x1b[0m%(message)s"
)
file_handler.setFormatter(formatter)
debug_handler.setFormatter(formatter)
stdout_handler.setFormatter(formatter)
sdebug_handler.setFormatter(formatter)

stdout_handler.addFilter(logging.Filter("desktopenv"))
sdebug_handler.addFilter(logging.Filter("desktopenv"))

logger.addHandler(file_handler)
logger.addHandler(debug_handler)
logger.addHandler(stdout_handler)
logger.addHandler(sdebug_handler)
#  }}} Logger Configs #

logger = logging.getLogger("desktopenv.experiment")


def config() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end evaluation on the benchmark"
    )

    # environment config
    parser.add_argument("--path_to_vm", type=str, default=None)
    parser.add_argument(
        "--provider_name",
        type=str,
        default="vmware",
        help="Virtualization provider (vmware, docker, aws, azure, gcp, virtualbox)",
    )
    parser.add_argument(
        "--headless", action="store_true", help="Run in headless machine"
    )
    parser.add_argument(
        "--action_space", type=str, default="pyautogui", help="Action type"
    )
    parser.add_argument(
        "--observation_type",
        choices=["screenshot", "a11y_tree", "screenshot_a11y_tree", "som"],
        default="screenshot",
        help="Observation type",
    )
    parser.add_argument("--screen_width", type=int, default=1920)
    parser.add_argument("--screen_height", type=int, default=1080)
    parser.add_argument("--sleep_after_execution", type=float, default=3.0)
    parser.add_argument("--max_steps", type=int, default=15)

    # agent config
    parser.add_argument("--max_trajectory_length", type=int, default=3)
    parser.add_argument(
        "--test_config_base_dir", type=str, default="evaluation_examples"
    )

    # lm config
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--temperature", type=float, default=1.0)

    # AgentS2 specific config
    parser.add_argument("--model_provider", type=str, default="openai")
    parser.add_argument(
        "--model_url",
        type=str,
        default="",
        help="The URL of the main generation model API.",
    )
    parser.add_argument(
        "--model_api_key",
        type=str,
        default="",
        help="The API key of the main generation model.",
    )
    parser.add_argument(
        "--model_temperature",
        type=float,
        default=None,
        help="Temperature to fix the generation model at (e.g. o3 can only be run with 1.0)",
    )

    # grounding model config
    parser.add_argument(
        "--ground_provider",
        type=str,
        required=True,
        help="The provider for the grounding model",
    )
    parser.add_argument(
        "--ground_url", type=str, required=True, help="The URL of the grounding model"
    )
    parser.add_argument(
        "--ground_api_key",
        type=str,
        default="",
        help="The API key of the grounding model.",
    )
    parser.add_argument(
        "--ground_model",
        type=str,
        required=True,
        help="The model name for the grounding model",
    )
    parser.add_argument(
        "--grounding_width",
        type=int,
        required=True,
        help="Width of screenshot image after processor rescaling",
    )
    parser.add_argument(
        "--grounding_height",
        type=int,
        required=True,
        help="Height of screenshot image after processor rescaling",
    )

    # example config
    parser.add_argument("--domain", type=str, default="all")
    parser.add_argument(
        "--test_all_meta_path", type=str, default="evaluation_examples/test_all.json"
    )

    # logging related
    parser.add_argument("--result_dir", type=str, default="./results")
    parser.add_argument(
        "--enable_latency_profiling",
        action="store_true",
        help="Enable local latency profiling outputs",
    )
    parser.add_argument(
        "--latency_file_name",
        type=str,
        default="latency_metrics.json",
        help="Per-task latency metrics file name written under each example result dir",
    )
    parser.add_argument(
        "--run_latency_file_name",
        type=str,
        default="run_latency_summary.json",
        help="Run-level latency summary file name written under model result dir",
    )
    parser.add_argument(
        "--latency_subdir",
        type=str,
        default="latency",
        help="Subdirectory under result_dir used for latency artifacts",
    )
    parser.add_argument(
        "--enable_memory_profiling",
        action="store_true",
        help="Enable host-side VMware memory profiling outputs",
    )
    parser.add_argument(
        "--memory_sample_interval_sec",
        type=float,
        default=5.0,
        help="Sampling interval in seconds for host-side VMware memory profiling",
    )
    parser.add_argument(
        "--memory_file_name",
        type=str,
        default="memory_metrics.json",
        help="Per-task memory metrics file name written under each example result dir",
    )
    parser.add_argument(
        "--run_memory_file_name",
        type=str,
        default="run_memory_summary.json",
        help="Run-level memory summary file name written under model result dir",
    )
    parser.add_argument(
        "--memory_subdir",
        type=str,
        default="memory",
        help="Subdirectory under result_dir used for memory artifacts",
    )
    args = parser.parse_args()

    return args


def _get_latency_metrics_path(args: argparse.Namespace, example_result_dir: str) -> str:
    relative_example_path = os.path.relpath(example_result_dir, args.result_dir)
    return os.path.join(
        args.result_dir,
        args.latency_subdir,
        relative_example_path,
        args.latency_file_name,
    )


def _load_latency_record(args: argparse.Namespace, example_result_dir: str) -> dict | None:
    latency_path = _get_latency_metrics_path(args, example_result_dir)
    if not os.path.exists(latency_path):
        return None
    try:
        with open(latency_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to read latency record {latency_path}: {e}")
        return None


def _summarize_latency_values(values: list[float]) -> dict:
    return {
        "count": len(values),
        "avg": (sum(values) / len(values)) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def _build_latency_aggregates(records: list[dict]) -> dict:
    task_latencies = [
        x.get("task_end_to_end_latency_sec")
        for x in records
        if x.get("task_end_to_end_latency_sec") is not None
    ]
    warmup_latencies = [
        x.get("warmup", {}).get("warmup_total_latency_sec")
        for x in records
        if x.get("warmup", {}).get("warmup_total_latency_sec") is not None
    ]
    step_avg_latencies = [
        x.get("steps", {}).get("avg_step_end_to_end_latency_sec")
        for x in records
        if x.get("steps", {}).get("avg_step_end_to_end_latency_sec") is not None
    ]

    return {
        "task_end_to_end_latency_sec": _summarize_latency_values(task_latencies),
        "warmup_total_latency_sec": _summarize_latency_values(warmup_latencies),
        "avg_step_end_to_end_latency_sec": _summarize_latency_values(step_avg_latencies),
    }


def _summarize_numeric_values(values: list[float]) -> dict:
    return {
        "count": len(values),
        "avg": (sum(values) / len(values)) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _rollout_progress_path(result_dir: str) -> str:
    return os.path.join(result_dir, ".rollout_progress.json")


def _safe_write_rollout_progress(result_dir: str, payload: dict) -> None:
    progress_path = _rollout_progress_path(result_dir)
    tmp_path = progress_path + ".tmp"
    body = dict(payload)
    body["updated_at"] = _utc_now_iso()
    try:
        os.makedirs(result_dir, exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False)
        os.replace(tmp_path, progress_path)
    except Exception as e:
        logger.debug(f"Failed to write rollout progress: {e}")


def _read_cmdline_tokens(pid: int) -> list[str]:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
    except OSError:
        return []

    if not raw:
        return []
    return [x for x in raw.decode("utf-8", errors="ignore").split("\x00") if x]


def _read_memory_kb_from_status(pid: int) -> tuple[int | None, int | None]:
    vm_rss_kb = None
    vm_size_kb = None
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        vm_rss_kb = int(parts[1])
                elif line.startswith("VmSize:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        vm_size_kb = int(parts[1])
    except OSError:
        return None, None

    return vm_rss_kb, vm_size_kb


def _read_children_pids(pid: int) -> list[int]:
    try:
        with open(f"/proc/{pid}/task/{pid}/children", "r", encoding="utf-8") as f:
            raw = f.read().strip()
    except OSError:
        return []

    if not raw:
        return []
    return [int(x) for x in raw.split() if x.isdigit()]


def _pid_exists(pid: int) -> bool:
    return os.path.exists(f"/proc/{pid}")


def _collect_process_tree(root_pid: int) -> list[int]:
    queue = [root_pid]
    visited = set()

    while queue:
        pid = queue.pop(0)
        if pid in visited or not _pid_exists(pid):
            continue
        visited.add(pid)
        queue.extend(_read_children_pids(pid))

    return sorted(visited)


def _find_vmware_vmx_pid(path_to_vm: str) -> int | None:
    if not path_to_vm:
        return None

    vmx_real = os.path.realpath(path_to_vm)
    try:
        proc_entries = os.listdir("/proc")
    except OSError:
        return None

    for entry in proc_entries:
        if not entry.isdigit():
            continue

        pid = int(entry)
        tokens = _read_cmdline_tokens(pid)
        if not tokens:
            continue

        if not any("vmware-vmx" in token for token in tokens[:3]):
            continue

        for token in tokens:
            if token.endswith(".vmx") and os.path.realpath(token) == vmx_real:
                return pid

    return None


def _aggregate_process_tree_memory_mb(root_pid: int) -> tuple[float | None, float | None, int]:
    pids = _collect_process_tree(root_pid)

    rss_total_kb = 0
    vms_total_kb = 0
    rss_found = False
    vms_found = False

    for pid in pids:
        vm_rss_kb, vm_size_kb = _read_memory_kb_from_status(pid)
        if vm_rss_kb is not None:
            rss_total_kb += vm_rss_kb
            rss_found = True
        if vm_size_kb is not None:
            vms_total_kb += vm_size_kb
            vms_found = True

    rss_mb = (rss_total_kb / 1024.0) if rss_found else None
    vms_mb = (vms_total_kb / 1024.0) if vms_found else None
    return rss_mb, vms_mb, len(pids)


class VmwareMemorySampler:
    def __init__(self, path_to_vm: str, sample_interval_sec: float):
        self.path_to_vm = os.path.realpath(path_to_vm) if path_to_vm else ""
        self.sample_interval_sec = sample_interval_sec if sample_interval_sec > 0 else 5.0

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._vm_pid: int | None = None
        self._lookup_failures = 0
        self._sampling_errors = 0

        self._samples: list[dict] = []
        self._task_windows: list[dict] = []
        self._active_task: dict | None = None

        self._profiling_start_iso: str | None = None
        self._profiling_end_iso: str | None = None

    def start(self) -> None:
        if self._thread is not None:
            return

        self._profiling_start_iso = _utc_now_iso()
        self._vm_pid = _find_vmware_vmx_pid(self.path_to_vm)
        if self._vm_pid is None:
            logger.warning(
                "Memory profiling: unable to find vmware-vmx pid for %s at start.",
                self.path_to_vm,
            )

        self._thread = threading.Thread(
            target=self._sample_loop,
            name="vmware-memory-sampler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            self._profiling_end_iso = _utc_now_iso()
            return

        self._stop_event.set()
        self._thread.join(timeout=max(1.0, self.sample_interval_sec * 2.0))
        self._profiling_end_iso = _utc_now_iso()

    def start_task(self, domain: str, example_id: str, example_result_dir: str) -> None:
        with self._lock:
            self._active_task = {
                "domain": domain,
                "example_id": example_id,
                "example_result_dir": example_result_dir,
                "task_start_iso": _utc_now_iso(),
                "task_start_unix_sec": time.time(),
            }

    def finish_task(self, status: str, error: str | None = None) -> None:
        with self._lock:
            if self._active_task is None:
                return

            completed = dict(self._active_task)
            completed.update(
                {
                    "task_end_iso": _utc_now_iso(),
                    "task_end_unix_sec": time.time(),
                    "status": status,
                    "error": error,
                }
            )
            self._task_windows.append(completed)
            self._active_task = None

    def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                self._sample_once()
            except Exception as e:
                with self._lock:
                    self._sampling_errors += 1
                    sampling_errors = self._sampling_errors
                if sampling_errors <= 3:
                    logger.warning("Memory profiling sample failed: %s", e)

            elapsed = time.perf_counter() - t0
            wait_s = max(self.sample_interval_sec - elapsed, 0.0)
            self._stop_event.wait(wait_s)

    def _sample_once(self) -> None:
        timestamp_unix_sec = time.time()
        timestamp_iso = _utc_now_iso()

        with self._lock:
            active_task = dict(self._active_task) if self._active_task is not None else None

        vm_pid = self._vm_pid
        if vm_pid is None or not _pid_exists(vm_pid):
            vm_pid = _find_vmware_vmx_pid(self.path_to_vm)
            self._vm_pid = vm_pid
            if vm_pid is None:
                with self._lock:
                    self._lookup_failures += 1

        sample = {
            "timestamp_iso": timestamp_iso,
            "timestamp_unix_sec": timestamp_unix_sec,
            "vm_pid": vm_pid,
            "lookup_ok": vm_pid is not None,
            "process_count": 0,
            "rss_mb": None,
            "vms_mb": None,
            "task": None,
        }

        if vm_pid is not None:
            rss_mb, vms_mb, process_count = _aggregate_process_tree_memory_mb(vm_pid)
            sample["rss_mb"] = rss_mb
            sample["vms_mb"] = vms_mb
            sample["process_count"] = process_count

        if active_task is not None:
            sample["task"] = {
                "domain": active_task.get("domain"),
                "example_id": active_task.get("example_id"),
                "example_result_dir": active_task.get("example_result_dir"),
            }

        with self._lock:
            self._samples.append(sample)

    def build_outputs(
        self,
        total_planned_tasks: int,
        successful_tasks: int,
        failed_tasks: int,
    ) -> tuple[list[dict], dict]:
        with self._lock:
            samples = [dict(x) for x in self._samples]
            task_windows = [dict(x) for x in self._task_windows]
            active_task = dict(self._active_task) if self._active_task is not None else None
            lookup_failures = self._lookup_failures
            sampling_errors = self._sampling_errors

        if active_task is not None:
            active_task.update(
                {
                    "task_end_iso": _utc_now_iso(),
                    "task_end_unix_sec": time.time(),
                    "status": "interrupted",
                    "error": "Task context still active when profiling stopped.",
                }
            )
            task_windows.append(active_task)

        per_task_payloads = []
        for task in task_windows:
            start_ts = task.get("task_start_unix_sec")
            end_ts = task.get("task_end_unix_sec")
            task_samples = [
                sample
                for sample in samples
                if sample.get("timestamp_unix_sec") is not None
                and start_ts is not None
                and end_ts is not None
                and start_ts <= sample["timestamp_unix_sec"] <= end_ts
            ]

            rss_values = [x["rss_mb"] for x in task_samples if x.get("rss_mb") is not None]
            vms_values = [x["vms_mb"] for x in task_samples if x.get("vms_mb") is not None]

            per_task_payloads.append(
                {
                    "profiling_enabled": True,
                    "sample_interval_sec": self.sample_interval_sec,
                    "domain": task.get("domain"),
                    "example_id": task.get("example_id"),
                    "status": task.get("status"),
                    "error": task.get("error"),
                    "timestamps": {
                        "task_start_iso": task.get("task_start_iso"),
                        "task_end_iso": task.get("task_end_iso"),
                    },
                    "sample_count": len(task_samples),
                    "memory_summary": {
                        "rss_mb": _summarize_numeric_values(rss_values),
                        "vms_mb": _summarize_numeric_values(vms_values),
                        "peak_rss_mb": max(rss_values) if rss_values else None,
                    },
                    "samples": task_samples,
                    "example_result_dir": task.get("example_result_dir"),
                }
            )

        all_rss_values = [x["rss_mb"] for x in samples if x.get("rss_mb") is not None]
        all_vms_values = [x["vms_mb"] for x in samples if x.get("vms_mb") is not None]

        summary = {
            "profiling_enabled": True,
            "sample_interval_sec": self.sample_interval_sec,
            "vmx_path": self.path_to_vm,
            "vm_pid_last_seen": self._vm_pid,
            "timestamps": {
                "profiling_start_iso": self._profiling_start_iso,
                "profiling_end_iso": self._profiling_end_iso or _utc_now_iso(),
            },
            "task_counts": {
                "planned": total_planned_tasks,
                "successful": successful_tasks,
                "failed": failed_tasks,
                "observed": len(task_windows),
            },
            "sampling": {
                "total_samples": len(samples),
                "lookup_failures": lookup_failures,
                "sampling_errors": sampling_errors,
            },
            "memory_aggregates": {
                "rss_mb": _summarize_numeric_values(all_rss_values),
                "vms_mb": _summarize_numeric_values(all_vms_values),
                "peak_rss_mb": max(all_rss_values) if all_rss_values else None,
            },
            "tasks": [
                {
                    "domain": x.get("domain"),
                    "example_id": x.get("example_id"),
                    "status": x.get("status"),
                    "sample_count": x.get("sample_count"),
                    "peak_rss_mb": x.get("memory_summary", {}).get("peak_rss_mb"),
                }
                for x in per_task_payloads
            ],
        }

        return per_task_payloads, summary


def _get_memory_metrics_path(args: argparse.Namespace, example_result_dir: str) -> str:
    relative_example_path = os.path.relpath(example_result_dir, args.result_dir)
    return os.path.join(
        args.result_dir,
        args.memory_subdir,
        relative_example_path,
        args.memory_file_name,
    )


def _write_memory_outputs(args: argparse.Namespace, per_task_payloads: list[dict], run_summary: dict) -> None:
    for payload in per_task_payloads:
        example_result_dir = payload.get("example_result_dir")
        if not example_result_dir:
            continue

        memory_path = _get_memory_metrics_path(args, example_result_dir)
        os.makedirs(os.path.dirname(memory_path), exist_ok=True)
        with open(memory_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    memory_model_root = os.path.join(
        args.result_dir,
        args.memory_subdir,
        args.action_space,
        args.observation_type,
        args.model,
    )
    os.makedirs(memory_model_root, exist_ok=True)
    run_summary_path = os.path.join(memory_model_root, args.run_memory_file_name)
    with open(run_summary_path, "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)
    logger.info(f"Wrote run memory summary: {run_summary_path}")


def test(args: argparse.Namespace, test_all_meta: dict) -> None:
    scores = []
    max_steps = args.max_steps
    profiling_enabled = getattr(args, "enable_latency_profiling", False)
    memory_profiling_enabled = getattr(args, "enable_memory_profiling", False)
    total_planned_tasks = sum(len(examples) for examples in test_all_meta.values())

    task_latency_records = []
    successful_tasks = 0
    failed_tasks = 0

    run_start_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    run_t0 = time.perf_counter()
    vm_initial_startup_latency_sec = None
    vmware_memory_sampler: VmwareMemorySampler | None = None

    # log args
    logger.info("Args: %s", args)

    _safe_write_rollout_progress(
        args.result_dir,
        {
            "state": "initializing",
            "task_index": 0,
            "task_total": total_planned_tasks,
            "step_index": 0,
            "step_total": max_steps,
            "successful_tasks": successful_tasks,
            "failed_tasks": failed_tasks,
        },
    )

    if total_planned_tasks == 0:
        _safe_write_rollout_progress(
            args.result_dir,
            {
                "state": "completed",
                "task_index": 0,
                "task_total": 0,
                "step_index": 0,
                "step_total": max_steps,
                "successful_tasks": 0,
                "failed_tasks": 0,
            },
        )
        logger.info(
            "No pending tasks after unfinished-task filtering; skipping environment startup."
        )
        if profiling_enabled:
            run_end_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            run_wall_latency_sec = time.perf_counter() - run_t0
            empty_aggregates = _build_latency_aggregates([])

            run_latency_summary = {
                "profiling_enabled": True,
                "timestamps": {
                    "run_start_iso": run_start_iso,
                    "run_end_iso": run_end_iso,
                },
                "run_wall_latency_sec": run_wall_latency_sec,
                "vm_initial_startup_latency_sec": vm_initial_startup_latency_sec,
                "task_counts": {
                    "planned": total_planned_tasks,
                    "successful": 0,
                    "failed": 0,
                    "reported": 0,
                    "reported_success": 0,
                    "reported_failed": 0,
                },
                "aggregates": empty_aggregates,
                "aggregates_by_status": {
                    "success": empty_aggregates,
                    "failed": empty_aggregates,
                },
            }

            latency_model_root = os.path.join(
                args.result_dir,
                args.latency_subdir,
                args.action_space,
                args.observation_type,
                args.model,
            )
            os.makedirs(latency_model_root, exist_ok=True)
            run_summary_path = os.path.join(
                latency_model_root, args.run_latency_file_name
            )
            with open(run_summary_path, "w", encoding="utf-8") as f:
                json.dump(run_latency_summary, f, indent=2)
            logger.info(f"Wrote run latency summary: {run_summary_path}")
        if memory_profiling_enabled:
            empty_memory_summary = {
                "profiling_enabled": True,
                "sample_interval_sec": args.memory_sample_interval_sec,
                "vmx_path": os.path.realpath(args.path_to_vm) if args.path_to_vm else None,
                "vm_pid_last_seen": None,
                "timestamps": {
                    "profiling_start_iso": run_start_iso,
                    "profiling_end_iso": _utc_now_iso(),
                },
                "task_counts": {
                    "planned": total_planned_tasks,
                    "successful": 0,
                    "failed": 0,
                    "observed": 0,
                },
                "sampling": {
                    "total_samples": 0,
                    "lookup_failures": 0,
                    "sampling_errors": 0,
                },
                "memory_aggregates": {
                    "rss_mb": _summarize_numeric_values([]),
                    "vms_mb": _summarize_numeric_values([]),
                    "peak_rss_mb": None,
                },
                "tasks": [],
            }
            _write_memory_outputs(args, [], empty_memory_summary)
        return

    # set wandb project
    cfg_args = {
        "path_to_vm": args.path_to_vm,
        "provider_name": args.provider_name,
        "headless": args.headless,
        "action_space": args.action_space,
        "observation_type": args.observation_type,
        "screen_width": args.screen_width,
        "screen_height": args.screen_height,
        "sleep_after_execution": args.sleep_after_execution,
        "max_steps": args.max_steps,
        "max_trajectory_length": args.max_trajectory_length,
        "model": args.model,
        "temperature": args.temperature,
        "result_dir": args.result_dir,
    }

    # AgentS2 configuration
    engine_params = {
        "engine_type": args.model_provider,
        "model": args.model,
        "base_url": getattr(args, "model_url", ""),
        "api_key": getattr(args, "model_api_key", ""),
        "temperature": getattr(args, "model_temperature", None),
    }
    engine_params_for_grounding = {
        "engine_type": args.ground_provider,
        "model": args.ground_model,
        "base_url": getattr(args, "ground_url", ""),
        "api_key": getattr(args, "ground_api_key", ""),
        "grounding_width": args.grounding_width,
        "grounding_height": args.grounding_height,
    }

    vm_start_t0 = time.perf_counter()
    env = DesktopEnv(
        provider_name=args.provider_name,
        path_to_vm=args.path_to_vm,
        action_space=args.action_space,
        screen_size=(args.screen_width, args.screen_height),
        headless=args.headless,
        os_type="Ubuntu",
        require_a11y_tree=args.observation_type
        in ["a11y_tree", "screenshot_a11y_tree", "som"],
        enable_proxy=True,
    )
    vm_initial_startup_latency_sec = time.perf_counter() - vm_start_t0

    if memory_profiling_enabled:
        vmware_memory_sampler = VmwareMemorySampler(
            args.path_to_vm,
            args.memory_sample_interval_sec,
        )
        vmware_memory_sampler.start()

    grounding_agent = OSWorldACI(
        env=env,
        platform="linux",
        engine_params_for_generation=engine_params,
        engine_params_for_grounding=engine_params_for_grounding,
        width=args.screen_width,
        height=args.screen_height,
    )
    agent = AgentS3(
        engine_params,
        grounding_agent,
        platform="linux",
    )

    _safe_write_rollout_progress(
        args.result_dir,
        {
            "state": "running",
            "task_index": 0,
            "task_total": total_planned_tasks,
            "step_index": 0,
            "step_total": max_steps,
            "successful_tasks": successful_tasks,
            "failed_tasks": failed_tasks,
        },
    )

    task_counter = 0
    for domain in tqdm(test_all_meta, desc="Domain"):
        for example_id in tqdm(test_all_meta[domain], desc="Example", leave=False):
            task_counter += 1
            config_file = os.path.join(
                args.test_config_base_dir, f"examples/{domain}/{example_id}.json"
            )
            with open(config_file, "r", encoding="utf-8") as f:
                example = json.load(f)

            logger.info(f"[Domain]: {domain}")
            logger.info(f"[Example ID]: {example_id}")

            instruction = example["instruction"]

            logger.info(f"[Instruction]: {instruction}")
            # wandb each example config settings
            cfg_args["instruction"] = instruction
            cfg_args["start_time"] = datetime.datetime.now().strftime(
                "%Y:%m:%d-%H:%M:%S"
            )
            # run.config.update(cfg_args)

            example_result_dir = os.path.join(
                args.result_dir,
                args.action_space,
                args.observation_type,
                args.model,
                domain,
                example_id,
            )
            os.makedirs(example_result_dir, exist_ok=True)

            progress_state = {
                "step_index": 0,
                "last_action": None,
            }

            def progress_callback(event: dict):
                if not isinstance(event, dict):
                    return

                step_index = event.get("step_index")
                if isinstance(step_index, int):
                    progress_state["step_index"] = step_index

                action_text = event.get("action")
                if action_text is not None:
                    progress_state["last_action"] = str(action_text)

                _safe_write_rollout_progress(
                    args.result_dir,
                    {
                        "state": event.get("state", "running"),
                        "task_index": task_counter,
                        "task_total": total_planned_tasks,
                        "step_index": progress_state["step_index"],
                        "step_total": max_steps,
                        "domain": domain,
                        "example_id": example_id,
                        "successful_tasks": successful_tasks,
                        "failed_tasks": failed_tasks,
                        "last_action": progress_state["last_action"],
                    },
                )

            _safe_write_rollout_progress(
                args.result_dir,
                {
                    "state": "running",
                    "task_index": task_counter,
                    "task_total": total_planned_tasks,
                    "step_index": 0,
                    "step_total": max_steps,
                    "domain": domain,
                    "example_id": example_id,
                    "successful_tasks": successful_tasks,
                    "failed_tasks": failed_tasks,
                    "last_action": None,
                },
            )

            # example start running
            if memory_profiling_enabled and vmware_memory_sampler is not None:
                vmware_memory_sampler.start_task(domain, example_id, example_result_dir)
            try:
                latency_record = lib_run_single.run_single_example(
                    agent,
                    env,
                    example,
                    max_steps,
                    instruction,
                    args,
                    example_result_dir,
                    scores,
                    current_task_index=task_counter,
                    total_tasks=total_planned_tasks,
                    domain=domain,
                    example_id=example_id,
                    progress_callback=progress_callback,
                )
                successful_tasks += 1
                _safe_write_rollout_progress(
                    args.result_dir,
                    {
                        "state": "task_succeeded",
                        "task_index": task_counter,
                        "task_total": total_planned_tasks,
                        "step_index": progress_state["step_index"],
                        "step_total": max_steps,
                        "domain": domain,
                        "example_id": example_id,
                        "successful_tasks": successful_tasks,
                        "failed_tasks": failed_tasks,
                        "last_action": progress_state["last_action"],
                    },
                )
                if profiling_enabled:
                    if latency_record is not None:
                        task_latency_records.append(latency_record)
                    else:
                        persisted_latency_record = _load_latency_record(
                            args, example_result_dir
                        )
                        if persisted_latency_record is not None:
                            task_latency_records.append(persisted_latency_record)
                if memory_profiling_enabled and vmware_memory_sampler is not None:
                    vmware_memory_sampler.finish_task("success")
            except Exception as e:
                failed_tasks += 1
                _safe_write_rollout_progress(
                    args.result_dir,
                    {
                        "state": "task_failed",
                        "task_index": task_counter,
                        "task_total": total_planned_tasks,
                        "step_index": progress_state["step_index"],
                        "step_total": max_steps,
                        "domain": domain,
                        "example_id": example_id,
                        "successful_tasks": successful_tasks,
                        "failed_tasks": failed_tasks,
                        "last_action": progress_state["last_action"],
                        "error": str(e),
                    },
                )
                logger.error(f"Exception in {domain}/{example_id}: {e}")
                # Only attempt to end recording if controller exists (not Docker provider)
                if hasattr(env, "controller") and env.controller is not None:
                    env.controller.end_recording(
                        os.path.join(example_result_dir, "recording.mp4")
                    )
                with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                    f.write(
                        json.dumps(
                            {"Error": f"Time limit exceeded in {domain}/{example_id}"}
                        )
                    )
                    f.write("\n")

                if profiling_enabled:
                    failed_latency_record = _load_latency_record(args, example_result_dir)
                    if failed_latency_record is not None:
                        task_latency_records.append(failed_latency_record)

                if memory_profiling_enabled and vmware_memory_sampler is not None:
                    vmware_memory_sampler.finish_task("failed", str(e))

    _safe_write_rollout_progress(
        args.result_dir,
        {
            "state": "completed",
            "task_index": total_planned_tasks,
            "task_total": total_planned_tasks,
            "step_index": 0,
            "step_total": max_steps,
            "successful_tasks": successful_tasks,
            "failed_tasks": failed_tasks,
        },
    )

    if vmware_memory_sampler is not None:
        vmware_memory_sampler.stop()

    env.close()
    if scores:
        logger.info(f"Average score: {sum(scores) / len(scores)}")
    else:
        logger.warning(
            "Average score unavailable: no successful task scores were recorded."
        )

    if profiling_enabled:
        run_end_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        run_wall_latency_sec = time.perf_counter() - run_t0

        success_latency_records = [
            x for x in task_latency_records if x.get("status") == "success"
        ]
        failed_latency_records = [
            x for x in task_latency_records if x.get("status") == "failed"
        ]

        run_latency_summary = {
            "profiling_enabled": True,
            "timestamps": {
                "run_start_iso": run_start_iso,
                "run_end_iso": run_end_iso,
            },
            "run_wall_latency_sec": run_wall_latency_sec,
            "vm_initial_startup_latency_sec": vm_initial_startup_latency_sec,
            "task_counts": {
                "planned": total_planned_tasks,
                "successful": successful_tasks,
                "failed": failed_tasks,
                "reported": len(task_latency_records),
                "reported_success": len(success_latency_records),
                "reported_failed": len(failed_latency_records),
            },
            "aggregates": _build_latency_aggregates(task_latency_records),
            "aggregates_by_status": {
                "success": _build_latency_aggregates(success_latency_records),
                "failed": _build_latency_aggregates(failed_latency_records),
            },
        }

        latency_model_root = os.path.join(
            args.result_dir,
            args.latency_subdir,
            args.action_space,
            args.observation_type,
            args.model,
        )
        os.makedirs(latency_model_root, exist_ok=True)
        run_summary_path = os.path.join(
            latency_model_root, args.run_latency_file_name
        )
        with open(run_summary_path, "w", encoding="utf-8") as f:
            json.dump(run_latency_summary, f, indent=2)
        logger.info(f"Wrote run latency summary: {run_summary_path}")

    if memory_profiling_enabled and vmware_memory_sampler is not None:
        per_task_memory_payloads, run_memory_summary = vmware_memory_sampler.build_outputs(
            total_planned_tasks=total_planned_tasks,
            successful_tasks=successful_tasks,
            failed_tasks=failed_tasks,
        )
        _write_memory_outputs(args, per_task_memory_payloads, run_memory_summary)


def get_unfinished(
    action_space, use_model, observation_type, result_dir, total_file_json
):
    target_dir = os.path.join(result_dir, action_space, observation_type, use_model)

    if not os.path.exists(target_dir):
        return total_file_json

    finished = {}
    for domain in os.listdir(target_dir):
        finished[domain] = []
        domain_path = os.path.join(target_dir, domain)
        if os.path.isdir(domain_path):
            for example_id in os.listdir(domain_path):
                if example_id == "onboard":
                    continue
                example_path = os.path.join(domain_path, example_id)
                if os.path.isdir(example_path):
                    if "result.txt" not in os.listdir(example_path):
                        # empty all files under example_id
                        for file in os.listdir(example_path):
                            os.remove(os.path.join(example_path, file))
                    else:
                        finished[domain].append(example_id)

    if not finished:
        return total_file_json

    for domain, examples in finished.items():
        if domain in total_file_json:
            total_file_json[domain] = [
                x for x in total_file_json[domain] if x not in examples
            ]

    return total_file_json


def get_result(action_space, use_model, observation_type, result_dir, total_file_json):
    target_dir = os.path.join(result_dir, action_space, observation_type, use_model)
    if not os.path.exists(target_dir):
        print("New experiment, no result yet.")
        return None

    all_result = []

    for domain in os.listdir(target_dir):
        domain_path = os.path.join(target_dir, domain)
        if os.path.isdir(domain_path):
            for example_id in os.listdir(domain_path):
                example_path = os.path.join(domain_path, example_id)
                if os.path.isdir(example_path):
                    if "result.txt" in os.listdir(example_path):
                        # empty all files under example_id
                        try:
                            all_result.append(
                                float(
                                    open(
                                        os.path.join(example_path, "result.txt"), "r"
                                    ).read()
                                )
                            )
                        except:
                            all_result.append(0.0)

    if not all_result:
        print("New experiment, no result yet.")
        return None
    else:
        print("Current Success Rate:", sum(all_result) / len(all_result) * 100, "%")
        return all_result


if __name__ == "__main__":
    ####### The complete version of the list of examples #######
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = config()

    # save args to json in result_dir/action_space/observation_type/model/args.json
    path_to_args = os.path.join(
        args.result_dir,
        args.action_space,
        args.observation_type,
        args.model,
        "args.json",
    )
    os.makedirs(os.path.dirname(path_to_args), exist_ok=True)
    with open(path_to_args, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=4)

    with open(args.test_all_meta_path, "r", encoding="utf-8") as f:
        test_all_meta = json.load(f)

    if args.domain != "all":
        test_all_meta = {args.domain: test_all_meta[args.domain]}

    test_file_list = get_unfinished(
        args.action_space,
        args.model,
        args.observation_type,
        args.result_dir,
        test_all_meta,
    )
    left_info = ""
    for domain in test_file_list:
        left_info += f"{domain}: {len(test_file_list[domain])}\n"
    logger.info(f"Left tasks:\n{left_info}")

    get_result(
        args.action_space,
        args.model,
        args.observation_type,
        args.result_dir,
        test_all_meta,
    )
    test(args, test_file_list)
