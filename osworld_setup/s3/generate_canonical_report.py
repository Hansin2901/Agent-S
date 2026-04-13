#!/usr/bin/env python3
"""Generate a comprehensive OSWorld report from canonical result roots.

The script reads:
- task outcomes from rollout `pyautogui/...` directories
- profiling summaries from `memory/...` and `latency/...`
- per-run configs and rollout logs
- existing BBON judge outputs

It writes normalized CSVs, plots, a summary JSON, and a Markdown report.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import textwrap
from collections import Counter
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "reports" / "osworld_canonical_report_20260407"

DEFAULT_RUN_ROOTS = [
    Path("/home/hansin/projects/CUA/OSWorld/results/no_browser_parallel_10vm_20260406_145242"),
    Path("/home/hansin/projects/CUA/OSWorld/results/no_browser_parallel_20260406_005325"),
    Path("/home/hansin/projects/CUA/OSWorld/results/no_browser_parallel_20260405_133310"),
    Path("/home/hansin/projects/CUA/OSWorld/results/no_browser_parallel_20260405_132843"),
    Path("/home/hansin/projects/CUA/OSWorld/results/no_browser_parallel_20260405_132302"),
]
DEFAULT_BBON_DIR = Path("/home/hansin/projects/CUA/OSWorld/results/bbon_judge_20260406_231712")
DEFAULT_EXISTING_PROFILING_PLOTS_DIR = Path(
    "/home/hansin/projects/CUA/OSWorld/results/no_browser_parallel_20260406_005325/rollout_logs/profiling_plots"
)

OBSERVATION_LABELS = {
    "screenshot_a11y_tree": "A11y+Screenshot",
    "screenshot": "Screenshot-only",
}

ROLLOUT_RE = re.compile(r"rollout_(\d+)$")
LOG_RE = re.compile(r"rollout_(\d+)(?:_retry(\d+))?\.log$")
BON_RE = re.compile(r"BoN(\d+)\.json$")
AVERAGE_SCORE_RE = re.compile(r"Average score:\s*([0-9.]+)")
TERMINAL_ERROR_RE = re.compile(r"\b([A-Za-z_]+(?:Error|Exception):.*)")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        action="append",
        dest="run_roots",
        help="Canonical run root. Can be passed multiple times.",
    )
    parser.add_argument(
        "--bbon-dir",
        default=str(DEFAULT_BBON_DIR),
        help="BBON judge output directory.",
    )
    parser.add_argument(
        "--existing-profiling-plots-dir",
        default=str(DEFAULT_EXISTING_PROFILING_PLOTS_DIR),
        help="Existing profiling plot output directory to reference in the report.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where the report and derived artifacts will be written.",
    )
    return parser.parse_args()


def safe_float(value) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def shorten_run_name(run_name: str) -> str:
    parts = run_name.split("_")
    if len(parts) >= 3:
        return parts[-2] + "_" + parts[-1]
    return run_name


def observation_label(observation_type: str | None) -> str:
    if not observation_type:
        return "Unknown observation"
    return OBSERVATION_LABELS.get(observation_type, observation_type)


def condition_label(observation_type: str | None, model: str | None) -> str:
    return f"{observation_label(observation_type)} | {model or 'unknown-model'}"


def load_json(path: Path) -> dict | list | None:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def load_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None


def format_value(value, digits: int = 3) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return ""
        return f"{float(value):.{digits}f}"
    return str(value).replace("|", "\\|")


def markdown_table(df: pd.DataFrame, digits: int = 3, max_rows: int | None = None) -> str:
    if df.empty:
        return "_No rows._"

    display = df.copy()
    if max_rows is not None:
        display = display.head(max_rows)

    display = display.fillna("")
    display = display.apply(lambda col: col.map(lambda v: format_value(v, digits=digits)))
    columns = list(display.columns)
    rows = display.values.tolist()

    widths = []
    for idx, col in enumerate(columns):
        width = len(str(col))
        for row in rows:
            width = max(width, len(str(row[idx])))
        widths.append(width)

    def render_row(values: list[str]) -> str:
        return "| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(values)) + " |"

    lines = [
        render_row(columns),
        "| " + " | ".join("-" * widths[i] for i in range(len(columns))) + " |",
    ]
    lines.extend(render_row(row) for row in rows)
    if max_rows is not None and len(df) > max_rows:
        lines.append("")
        lines.append(f"_Showing first {max_rows} of {len(df)} rows._")
    return "\n".join(lines)


def canonical_link(path: Path) -> str:
    return f"[{path.name}]({path.as_posix()})"


def parse_rollout_number(name: str) -> int | None:
    match = ROLLOUT_RE.match(name)
    if not match:
        return None
    return int(match.group(1))


def parse_rollout_log(path: Path) -> dict:
    text = load_text(path) or ""
    lines = [ANSI_RE.sub("", line).rstrip() for line in text.splitlines() if line.strip()]
    last_line = lines[-1] if lines else ""

    match = LOG_RE.match(path.name)
    rollout_num = int(match.group(1)) if match else None
    retry_index = int(match.group(2)) if match and match.group(2) is not None else 0

    avg_score = None
    avg_match = AVERAGE_SCORE_RE.search(text)
    if avg_match:
        avg_score = safe_float(avg_match.group(1))

    tail_lines = lines[-25:]
    terminal_error = ""
    if any("Traceback (most recent call last):" in line for line in tail_lines) or TERMINAL_ERROR_RE.search(last_line):
        error_lines = []
        for line in tail_lines:
            match_error = TERMINAL_ERROR_RE.search(line)
            if match_error:
                error_lines.append(match_error.group(1))
        terminal_error = error_lines[-1] if error_lines else last_line

    return {
        "log_path": path.as_posix(),
        "rollout": f"rollout_{rollout_num}" if rollout_num is not None else "",
        "rollout_num": rollout_num,
        "retry_index": retry_index,
        "avg_score_from_log": avg_score,
        "terminal_error": terminal_error,
        "last_nonempty_line": last_line,
        "line_count": len(lines),
    }


def scan_run_metadata(run_root: Path) -> dict:
    config_path = run_root / "rollout_logs" / "run_config.json"
    config = load_json(config_path) or {}
    if not isinstance(config, dict):
        config = {}

    rollout_dirs = sorted(
        path
        for path in run_root.glob("rollout_*")
        if path.is_dir() and path.name != "rollout_logs"
    )

    log_records = [
        parse_rollout_log(path)
        for path in sorted((run_root / "rollout_logs").glob("rollout_*.log"))
    ]
    log_df = pd.DataFrame(log_records)
    latest_logs = pd.DataFrame()
    if not log_df.empty:
        latest_logs = (
            log_df.sort_values(["rollout_num", "retry_index"])
            .groupby("rollout", as_index=False)
            .tail(1)
            .reset_index(drop=True)
        )

    return {
        "run_root": run_root.as_posix(),
        "run_name": run_root.name,
        "run_short": shorten_run_name(run_root.name),
        "config_path": config_path.as_posix() if config_path.exists() else "",
        "configured_model": config.get("model"),
        "configured_observation_type": config.get("observation_type"),
        "configured_condition": condition_label(
            config.get("observation_type"), config.get("model")
        ),
        "configured_max_steps": config.get("max_steps"),
        "configured_result_dirs_count": (
            len(config.get("result_dirs", [])) if isinstance(config.get("result_dirs"), list) else None
        ),
        "configured_memory_profiling": config.get("enable_memory_profiling"),
        "configured_latency_profiling": config.get("enable_latency_profiling"),
        "configured_test_meta_path": config.get("test_all_meta_path"),
        "rollout_count": len(rollout_dirs),
        "rollout_log_count": len(log_records),
        "rollout_dirs": rollout_dirs,
        "log_records": log_df,
        "latest_logs": latest_logs,
    }


def count_jsonl_lines(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except Exception:
        return None


def collect_outcome_records(run_root: Path) -> list[dict]:
    records: list[dict] = []
    for rollout_dir in sorted(run_root.glob("rollout_*")):
        if not rollout_dir.is_dir() or rollout_dir.name == "rollout_logs":
            continue
        rollout_num = parse_rollout_number(rollout_dir.name)
        pyautogui_dir = rollout_dir / "pyautogui"
        if not pyautogui_dir.exists():
            continue
        for observation_dir in sorted(path for path in pyautogui_dir.iterdir() if path.is_dir()):
            for model_dir in sorted(path for path in observation_dir.iterdir() if path.is_dir()):
                for domain_dir in sorted(path for path in model_dir.iterdir() if path.is_dir()):
                    for task_dir in sorted(path for path in domain_dir.iterdir() if path.is_dir()):
                        result_path = task_dir / "result.txt"
                        result_value = safe_float(load_text(result_path).strip()) if result_path.exists() else None
                        fact_captions_path = task_dir / "fact_captions.jsonl"
                        traj_path = task_dir / "traj.jsonl"
                        records.append(
                            {
                                "run_root": run_root.as_posix(),
                                "run_name": run_root.name,
                                "run_short": shorten_run_name(run_root.name),
                                "rollout": rollout_dir.name,
                                "rollout_num": rollout_num,
                                "rollout_uid": f"{shorten_run_name(run_root.name)}/{rollout_dir.name}",
                                "observation_type": observation_dir.name,
                                "observation_label": observation_label(observation_dir.name),
                                "model": model_dir.name,
                                "condition": condition_label(observation_dir.name, model_dir.name),
                                "domain": domain_dir.name,
                                "task_id": task_dir.name,
                                "task_key": f"{domain_dir.name}/{task_dir.name}",
                                "task_dir": task_dir.as_posix(),
                                "result_path": result_path.as_posix() if result_path.exists() else "",
                                "result_value": result_value,
                                "fact_captions_path": fact_captions_path.as_posix() if fact_captions_path.exists() else "",
                                "fact_caption_count": count_jsonl_lines(fact_captions_path),
                                "traj_path": traj_path.as_posix() if traj_path.exists() else "",
                            }
                        )
    return records


def collect_memory_records(run_root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    rollout_records: list[dict] = []
    task_records: list[dict] = []
    sample_records: list[dict] = []
    for summary_path in sorted(run_root.glob("rollout_*/memory/pyautogui/*/*/run_memory_summary.json")):
        rollout_dir = summary_path.parents[4]
        observation_type = summary_path.parents[1].name
        model = summary_path.parents[0].name
        payload = load_json(summary_path) or {}
        if not isinstance(payload, dict):
            continue
        task_counts = payload.get("task_counts", {}) or {}
        sampling = payload.get("sampling", {}) or {}
        aggregates = payload.get("memory_aggregates", {}) or {}
        rss = aggregates.get("rss_mb", {}) or {}
        vms = aggregates.get("vms_mb", {}) or {}
        rollout_records.append(
            {
                "run_root": run_root.as_posix(),
                "run_name": run_root.name,
                "run_short": shorten_run_name(run_root.name),
                "rollout": rollout_dir.name,
                "rollout_num": parse_rollout_number(rollout_dir.name),
                "rollout_uid": f"{shorten_run_name(run_root.name)}/{rollout_dir.name}",
                "observation_type": observation_type,
                "model": model,
                "condition": condition_label(observation_type, model),
                "summary_path": summary_path.as_posix(),
                "sample_interval_sec": safe_float(payload.get("sample_interval_sec")),
                "planned_tasks": safe_float(task_counts.get("planned")),
                "successful_tasks": safe_float(task_counts.get("successful")),
                "failed_tasks": safe_float(task_counts.get("failed")),
                "observed_tasks": safe_float(task_counts.get("observed")),
                "total_samples": safe_float(sampling.get("total_samples")),
                "lookup_failures": safe_float(sampling.get("lookup_failures")),
                "sampling_errors": safe_float(sampling.get("sampling_errors")),
                "avg_rss_mb": safe_float(rss.get("avg")),
                "min_rss_mb": safe_float(rss.get("min")),
                "max_rss_mb": safe_float(rss.get("max")),
                "avg_vms_mb": safe_float(vms.get("avg")),
                "min_vms_mb": safe_float(vms.get("min")),
                "max_vms_mb": safe_float(vms.get("max")),
                "peak_rss_mb": safe_float(aggregates.get("peak_rss_mb")),
            }
        )

    for metrics_path in sorted(run_root.glob("rollout_*/memory/pyautogui/*/*/*/*/memory_metrics.json")):
        rollout_dir = metrics_path.parents[6]
        observation_type = metrics_path.parents[3].name
        model = metrics_path.parents[2].name
        domain = metrics_path.parents[1].name
        task_id = metrics_path.parents[0].name
        payload = load_json(metrics_path) or {}
        if not isinstance(payload, dict):
            continue
        memory_summary = payload.get("memory_summary", {}) or {}
        rss = memory_summary.get("rss_mb", {}) or {}
        vms = memory_summary.get("vms_mb", {}) or {}
        timestamps = payload.get("timestamps", {}) or {}
        samples = payload.get("samples", []) or []
        task_records.append(
            {
                "run_root": run_root.as_posix(),
                "run_name": run_root.name,
                "run_short": shorten_run_name(run_root.name),
                "rollout": rollout_dir.name,
                "rollout_num": parse_rollout_number(rollout_dir.name),
                "rollout_uid": f"{shorten_run_name(run_root.name)}/{rollout_dir.name}",
                "observation_type": observation_type,
                "model": model,
                "condition": condition_label(observation_type, model),
                "domain": domain,
                "task_id": task_id,
                "task_key": f"{domain}/{task_id}",
                "metrics_path": metrics_path.as_posix(),
                "status": payload.get("status"),
                "sample_interval_sec": safe_float(payload.get("sample_interval_sec")),
                "sample_count": safe_float(payload.get("sample_count")),
                "rss_avg_mb": safe_float(rss.get("avg")),
                "rss_min_mb": safe_float(rss.get("min")),
                "rss_max_mb": safe_float(rss.get("max")),
                "vms_avg_mb": safe_float(vms.get("avg")),
                "vms_min_mb": safe_float(vms.get("min")),
                "vms_max_mb": safe_float(vms.get("max")),
                "task_start_iso": timestamps.get("task_start_iso"),
                "task_end_iso": timestamps.get("task_end_iso"),
                "example_result_dir": payload.get("example_result_dir"),
                "sample_rows": len(samples),
            }
        )
        for sample in samples:
            sample_records.append(
                {
                    "run_root": run_root.as_posix(),
                    "run_name": run_root.name,
                    "run_short": shorten_run_name(run_root.name),
                    "rollout": rollout_dir.name,
                    "rollout_num": parse_rollout_number(rollout_dir.name),
                    "rollout_uid": f"{shorten_run_name(run_root.name)}/{rollout_dir.name}",
                    "observation_type": observation_type,
                    "model": model,
                    "condition": condition_label(observation_type, model),
                    "domain": domain,
                    "task_id": task_id,
                    "task_key": f"{domain}/{task_id}",
                    "timestamp_iso": sample.get("timestamp_iso"),
                    "timestamp_unix_sec": safe_float(sample.get("timestamp_unix_sec")),
                    "rss_mb": safe_float(sample.get("rss_mb")),
                    "vms_mb": safe_float(sample.get("vms_mb")),
                    "lookup_ok": sample.get("lookup_ok"),
                    "process_count": safe_float(sample.get("process_count")),
                }
            )
    return rollout_records, task_records, sample_records


def collect_latency_records(run_root: Path) -> tuple[list[dict], list[dict]]:
    rollout_records: list[dict] = []
    task_records: list[dict] = []
    for summary_path in sorted(run_root.glob("rollout_*/latency/pyautogui/*/*/run_latency_summary.json")):
        rollout_dir = summary_path.parents[4]
        observation_type = summary_path.parents[1].name
        model = summary_path.parents[0].name
        payload = load_json(summary_path) or {}
        if not isinstance(payload, dict):
            continue
        task_counts = payload.get("task_counts", {}) or {}
        aggregates = payload.get("aggregates", {}) or {}
        task_latency = aggregates.get("task_end_to_end_latency_sec", {}) or {}
        warmup = aggregates.get("warmup_total_latency_sec", {}) or {}
        avg_step = aggregates.get("avg_step_end_to_end_latency_sec", {}) or {}
        rollout_records.append(
            {
                "run_root": run_root.as_posix(),
                "run_name": run_root.name,
                "run_short": shorten_run_name(run_root.name),
                "rollout": rollout_dir.name,
                "rollout_num": parse_rollout_number(rollout_dir.name),
                "rollout_uid": f"{shorten_run_name(run_root.name)}/{rollout_dir.name}",
                "observation_type": observation_type,
                "model": model,
                "condition": condition_label(observation_type, model),
                "summary_path": summary_path.as_posix(),
                "run_wall_latency_sec": safe_float(payload.get("run_wall_latency_sec")),
                "vm_initial_startup_latency_sec": safe_float(payload.get("vm_initial_startup_latency_sec")),
                "planned_tasks": safe_float(task_counts.get("planned")),
                "successful_tasks": safe_float(task_counts.get("successful")),
                "failed_tasks": safe_float(task_counts.get("failed")),
                "reported_tasks": safe_float(task_counts.get("reported")),
                "task_latency_avg_sec": safe_float(task_latency.get("avg")),
                "task_latency_min_sec": safe_float(task_latency.get("min")),
                "task_latency_max_sec": safe_float(task_latency.get("max")),
                "warmup_avg_sec": safe_float(warmup.get("avg")),
                "avg_step_latency_avg_sec": safe_float(avg_step.get("avg")),
            }
        )

    for metrics_path in sorted(run_root.glob("rollout_*/latency/pyautogui/*/*/*/*/latency_metrics.json")):
        rollout_dir = metrics_path.parents[6]
        observation_type = metrics_path.parents[3].name
        model = metrics_path.parents[2].name
        domain = metrics_path.parents[1].name
        task_id = metrics_path.parents[0].name
        payload = load_json(metrics_path) or {}
        if not isinstance(payload, dict):
            continue
        steps = payload.get("steps", {}) or {}
        actions = payload.get("actions", {}) or {}
        warmup = payload.get("warmup", {}) or {}
        task_records.append(
            {
                "run_root": run_root.as_posix(),
                "run_name": run_root.name,
                "run_short": shorten_run_name(run_root.name),
                "rollout": rollout_dir.name,
                "rollout_num": parse_rollout_number(rollout_dir.name),
                "rollout_uid": f"{shorten_run_name(run_root.name)}/{rollout_dir.name}",
                "observation_type": observation_type,
                "model": model,
                "condition": condition_label(observation_type, model),
                "domain": domain,
                "task_id": task_id,
                "task_key": f"{domain}/{task_id}",
                "metrics_path": metrics_path.as_posix(),
                "status": payload.get("status"),
                "task_error": payload.get("task_error"),
                "task_end_to_end_latency_sec": safe_float(payload.get("task_end_to_end_latency_sec")),
                "vm_reset_startup_latency_sec": safe_float(payload.get("vm_reset_startup_latency_sec")),
                "warmup_total_latency_sec": safe_float(warmup.get("warmup_total_latency_sec")),
                "agent_reset_latency_sec": safe_float(warmup.get("agent_reset_latency_sec")),
                "env_reset_and_first_obs_latency_sec": safe_float(warmup.get("env_reset_and_first_obs_latency_sec")),
                "first_obs_latency_sec": safe_float(warmup.get("first_obs_latency_sec")),
                "explicit_wait_latency_sec": safe_float(warmup.get("explicit_wait_latency_sec")),
                "step_count": safe_float(steps.get("count")),
                "step_total_latency_sec": safe_float(steps.get("total_step_end_to_end_latency_sec")),
                "step_avg_latency_sec": safe_float(steps.get("avg_step_end_to_end_latency_sec")),
                "step_min_latency_sec": safe_float(steps.get("min_step_end_to_end_latency_sec")),
                "step_max_latency_sec": safe_float(steps.get("max_step_end_to_end_latency_sec")),
                "action_count": safe_float(actions.get("count")),
                "action_total_latency_sec": safe_float(actions.get("total_action_execution_latency_sec")),
                "action_avg_latency_sec": safe_float(actions.get("avg_action_execution_latency_sec")),
                "action_min_latency_sec": safe_float(actions.get("min_action_execution_latency_sec")),
                "action_max_latency_sec": safe_float(actions.get("max_action_execution_latency_sec")),
            }
        )
    return rollout_records, task_records


def collect_bbon_records(bbon_dir: Path) -> tuple[list[dict], list[dict]]:
    round_records: list[dict] = []
    selection_records: list[dict] = []
    for bon_path in sorted(bbon_dir.glob("BoN*.json")):
        match = BON_RE.match(bon_path.name)
        if not match:
            continue
        round_num = int(match.group(1))
        payload = load_json(bon_path) or {}
        if not isinstance(payload, dict):
            continue
        score = payload.get("score", {}) or {}
        res = score.get("res", [None, None])
        round_records.append(
            {
                "round": round_num,
                "file_path": bon_path.as_posix(),
                "task_count": sum(1 for key in payload if key != "score"),
                "optimal": safe_float(score.get("optimal")),
                "minimum": safe_float(score.get("minimum")),
                "expected_value": safe_float(score.get("expected_value")),
                "gain": safe_float(res[0] if len(res) > 0 else None),
                "maximum_gain": safe_float(res[1] if len(res) > 1 else None),
                "actual_score": safe_float(score.get("actual score")),
            }
        )
        for task_key, task_payload in payload.items():
            if task_key == "score" or not isinstance(task_payload, dict):
                continue
            selected_trajectory = task_payload.get("selected_trajectory")
            selected_run = ""
            selected_rollout = ""
            if isinstance(selected_trajectory, str):
                parts = Path(selected_trajectory).parts
                if "results" in parts:
                    results_idx = parts.index("results")
                    if len(parts) > results_idx + 2:
                        selected_run = parts[results_idx + 1]
                        selected_rollout = parts[results_idx + 2]
            selection_records.append(
                {
                    "round": round_num,
                    "task_key": task_key,
                    "selected_trajectory": selected_trajectory,
                    "selected_run_name": selected_run,
                    "selected_run_short": shorten_run_name(selected_run) if selected_run else "",
                    "selected_rollout": selected_rollout,
                    "selected_rollout_uid": (
                        f"{shorten_run_name(selected_run)}/{selected_rollout}" if selected_run and selected_rollout else ""
                    ),
                    "answer": task_payload.get("answer"),
                    "thoughts_length": len(task_payload.get("thoughts", "")),
                }
            )
    return round_records, selection_records


def build_run_inventory(run_meta_records: list[dict], outcome_df: pd.DataFrame, latest_logs_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for meta in run_meta_records:
        run_root = meta["run_root"]
        run_outcomes = outcome_df[outcome_df["run_root"] == run_root] if not outcome_df.empty else pd.DataFrame()
        log_row = latest_logs_df[latest_logs_df["run_root"] == run_root] if not latest_logs_df.empty else pd.DataFrame()

        discovered_models = ",".join(sorted(run_outcomes["model"].dropna().unique())) if not run_outcomes.empty else ""
        discovered_observations = ",".join(sorted(run_outcomes["observation_type"].dropna().unique())) if not run_outcomes.empty else ""
        discovered_conditions = ",".join(sorted(run_outcomes["condition"].dropna().unique())) if not run_outcomes.empty else ""
        log_errors = ""
        if not log_row.empty:
            errors = [line for line in log_row["terminal_error"].fillna("").tolist() if line]
            if errors:
                log_errors = " | ".join(sorted(set(errors)))

        rows.append(
            {
                "run_name": meta["run_name"],
                "run_short": meta["run_short"],
                "run_root": meta["run_root"],
                "configured_condition": meta["configured_condition"],
                "configured_model": meta["configured_model"],
                "configured_observation_type": meta["configured_observation_type"],
                "configured_max_steps": meta["configured_max_steps"],
                "configured_result_dirs_count": meta["configured_result_dirs_count"],
                "rollout_count": meta["rollout_count"],
                "rollout_log_count": meta["rollout_log_count"],
                "discovered_conditions": discovered_conditions,
                "discovered_models": discovered_models,
                "discovered_observations": discovered_observations,
                "discovered_outcome_records": len(run_outcomes),
                "discovered_unique_tasks": run_outcomes["task_key"].nunique() if not run_outcomes.empty else 0,
                "discovered_rollouts_with_outcomes": run_outcomes["rollout"].nunique() if not run_outcomes.empty else 0,
                "latest_log_errors": log_errors,
                "configured_test_meta_path": meta["configured_test_meta_path"],
            }
        )
    return pd.DataFrame(rows).sort_values("run_name").reset_index(drop=True)


def build_latest_log_table(run_meta_records: list[dict]) -> pd.DataFrame:
    rows: list[dict] = []
    for meta in run_meta_records:
        latest = meta["latest_logs"]
        if latest.empty:
            continue
        tmp = latest.copy()
        tmp["run_root"] = meta["run_root"]
        tmp["run_name"] = meta["run_name"]
        tmp["run_short"] = meta["run_short"]
        rows.append(tmp)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def build_rollout_summary(outcome_df: pd.DataFrame, latest_logs_df: pd.DataFrame) -> pd.DataFrame:
    if outcome_df.empty:
        return pd.DataFrame()
    summary = (
        outcome_df.groupby(
            ["run_root", "run_name", "run_short", "rollout", "rollout_num", "rollout_uid", "observation_type", "model", "condition"],
            dropna=False,
        )
        .agg(
            task_records=("task_key", "count"),
            unique_tasks=("task_key", "nunique"),
            total_score=("result_value", "sum"),
            mean_task_score=("result_value", "mean"),
            nonzero_tasks=("result_value", lambda s: int((s.fillna(0) > 0).sum())),
            fact_caption_files=("fact_caption_count", lambda s: int(s.notna().sum())),
            fact_caption_lines=("fact_caption_count", "sum"),
        )
        .reset_index()
    )
    if not latest_logs_df.empty:
        merged = latest_logs_df[
            ["run_root", "rollout", "retry_index", "avg_score_from_log", "terminal_error", "last_nonempty_line"]
        ].copy()
        summary = summary.merge(merged, how="left", on=["run_root", "rollout"])
    summary["score_delta_vs_log_avg"] = summary["mean_task_score"] - summary["avg_score_from_log"]
    return summary.sort_values(["condition", "run_name", "rollout_num"]).reset_index(drop=True)


def build_condition_summary(outcome_df: pd.DataFrame, rollout_summary_df: pd.DataFrame) -> pd.DataFrame:
    if outcome_df.empty:
        return pd.DataFrame()
    base = (
        outcome_df.groupby(["condition", "observation_type", "model"], dropna=False)
        .agg(
            outcome_records=("task_key", "count"),
            unique_tasks=("task_key", "nunique"),
            rollouts_with_outcomes=("rollout_uid", "nunique"),
            mean_task_score=("result_value", "mean"),
            median_task_score=("result_value", "median"),
            min_task_score=("result_value", "min"),
            max_task_score=("result_value", "max"),
            nonzero_tasks=("result_value", lambda s: int((s.fillna(0) > 0).sum())),
        )
        .reset_index()
    )
    rollout_stats = (
        rollout_summary_df.groupby("condition", dropna=False)
        .agg(
            mean_rollout_total=("total_score", "mean"),
            min_rollout_total=("total_score", "min"),
            max_rollout_total=("total_score", "max"),
        )
        .reset_index()
    )
    merged = base.merge(rollout_stats, on="condition", how="left")
    merged["nonzero_task_rate"] = merged["nonzero_tasks"] / merged["outcome_records"]
    return merged.sort_values(["observation_type", "model"]).reset_index(drop=True)


def build_failure_summary(
    run_inventory_df: pd.DataFrame,
    rollout_summary_df: pd.DataFrame,
    latency_rollout_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    configured_rollouts = int(run_inventory_df["rollout_count"].sum()) if not run_inventory_df.empty else 0
    outcome_rollouts = int(rollout_summary_df["rollout_uid"].nunique()) if not rollout_summary_df.empty else 0
    zero_outcome_rollouts = max(0, configured_rollouts - outcome_rollouts)

    latency_failed_rollouts = 0
    latency_failed_tasks = 0.0
    rollout_failure_rows = pd.DataFrame()
    if not latency_rollout_df.empty:
        rollout_failure_rows = latency_rollout_df[latency_rollout_df["failed_tasks"].fillna(0) > 0].copy()
        latency_failed_rollouts = int(rollout_failure_rows["rollout_uid"].nunique())
        latency_failed_tasks = float(rollout_failure_rows["failed_tasks"].fillna(0).sum())

    failure_summary_df = pd.DataFrame(
        [
            {
                "configured_rollouts": configured_rollouts,
                "rollouts_with_outcomes": outcome_rollouts,
                "rollouts_with_zero_outcomes": zero_outcome_rollouts,
                "latency_failed_rollouts": latency_failed_rollouts,
                "latency_failed_tasks": latency_failed_tasks,
            }
        ]
    )
    return failure_summary_df, rollout_failure_rows


def build_task_condition_summary(outcome_df: pd.DataFrame) -> pd.DataFrame:
    if outcome_df.empty:
        return pd.DataFrame()
    summary = (
        outcome_df.groupby(["task_key", "domain", "condition", "observation_type", "model"], dropna=False)
        .agg(
            rollout_count=("rollout_uid", "nunique"),
            mean_score=("result_value", "mean"),
            median_score=("result_value", "median"),
            min_score=("result_value", "min"),
            max_score=("result_value", "max"),
            nonzero_count=("result_value", lambda s: int((s.fillna(0) > 0).sum())),
        )
        .reset_index()
    )
    summary["nonzero_rate"] = summary["nonzero_count"] / summary["rollout_count"]
    return summary.sort_values(["task_key", "condition"]).reset_index(drop=True)


def prepare_heatmap_table(task_condition_df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    if task_condition_df.empty:
        return pd.DataFrame()
    pivot = (
        task_condition_df.pivot_table(index="task_key", columns="condition", values=value_col, aggfunc="mean")
        .sort_index()
        .sort_index(axis=1)
    )
    return pivot


def build_ordered_rollout_dirs(outcome_df: pd.DataFrame, run_roots: list[Path]) -> pd.DataFrame:
    if outcome_df.empty:
        return pd.DataFrame()
    order_map = {path.as_posix(): idx for idx, path in enumerate(run_roots)}
    rollout_df = (
        outcome_df[
            ["run_root", "run_name", "run_short", "rollout", "rollout_num", "observation_type", "model", "condition"]
        ]
        .drop_duplicates()
        .copy()
    )
    rollout_df["run_root_order"] = rollout_df["run_root"].map(order_map)
    rollout_df["rollout_uid"] = rollout_df["run_short"] + "/" + rollout_df["rollout"]
    rollout_df["result_dir"] = rollout_df.apply(
        lambda row: (
            Path(row["run_root"])
            / row["rollout"]
            / "pyautogui"
            / row["observation_type"]
            / row["model"]
        ).as_posix(),
        axis=1,
    )
    return rollout_df.sort_values(["run_root_order", "rollout_num"]).reset_index(drop=True)


def build_bbon_with_round1(
    bbon_round_df: pd.DataFrame,
    bbon_selection_df: pd.DataFrame,
    outcome_df: pd.DataFrame,
    run_roots: list[Path],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if outcome_df.empty:
        return bbon_round_df.copy(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    ordered_rollouts = build_ordered_rollout_dirs(outcome_df, run_roots)
    if ordered_rollouts.empty:
        return bbon_round_df.copy(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    first_rollout = ordered_rollouts.iloc[0]
    baseline_mask = (
        (outcome_df["run_root"] == first_rollout["run_root"])
        & (outcome_df["rollout"] == first_rollout["rollout"])
        & (outcome_df["observation_type"] == first_rollout["observation_type"])
        & (outcome_df["model"] == first_rollout["model"])
    )
    baseline_outcomes = outcome_df[baseline_mask].copy()
    baseline_total_score = float(baseline_outcomes["result_value"].fillna(0).sum())

    round1_row = pd.DataFrame(
        [
            {
                "round": 1,
                "file_path": first_rollout["result_dir"],
                "task_count": 0,
                "optimal": baseline_total_score,
                "minimum": baseline_total_score,
                "expected_value": baseline_total_score,
                "gain": 0.0,
                "maximum_gain": 0.0,
                "actual_score": baseline_total_score,
            }
        ]
    )
    bbon_with_round1 = pd.concat([round1_row, bbon_round_df], ignore_index=True)
    bbon_with_round1 = bbon_with_round1.sort_values("round").reset_index(drop=True)

    task_keys = sorted(bbon_selection_df["task_key"].dropna().unique()) if not bbon_selection_df.empty else []
    if not task_keys:
        return bbon_with_round1, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    selection_scores = bbon_selection_df.merge(
        outcome_df[
            ["run_name", "rollout", "task_key", "result_value"]
        ].rename(columns={"run_name": "selected_run_name", "rollout": "selected_rollout", "result_value": "selected_score"}),
        on=["selected_run_name", "selected_rollout", "task_key"],
        how="left",
    )

    round1_task_scores = (
        baseline_outcomes[baseline_outcomes["task_key"].isin(task_keys)][["task_key", "result_value"]]
        .rename(columns={"result_value": "selected_score"})
        .copy()
    )
    round1_task_scores["round"] = 1
    round1_task_scores["selected_run_name"] = first_rollout["run_name"]
    round1_task_scores["selected_rollout"] = first_rollout["rollout"]
    round1_task_scores["selected_rollout_uid"] = f"{first_rollout['run_short']}/{first_rollout['rollout']}"
    round1_task_scores["selected_trajectory"] = first_rollout["result_dir"]

    selection_scores = pd.concat(
        [
            round1_task_scores[
                ["round", "task_key", "selected_trajectory", "selected_run_name", "selected_rollout", "selected_rollout_uid", "selected_score"]
            ],
            selection_scores[
                ["round", "task_key", "selected_trajectory", "selected_run_name", "selected_rollout", "selected_rollout_uid", "selected_score"]
            ],
        ],
        ignore_index=True,
    )
    selection_scores = selection_scores.sort_values(["task_key", "round"]).reset_index(drop=True)

    ordered_rollouts = ordered_rollouts.reset_index(drop=True)
    ordered_rollouts["round"] = ordered_rollouts.index + 1
    outcome_with_round = outcome_df.merge(
        ordered_rollouts[
            ["run_root", "rollout", "observation_type", "model", "round"]
        ],
        on=["run_root", "rollout", "observation_type", "model"],
        how="inner",
    )

    comparison_records: list[dict] = []
    candidate_records: list[dict] = []
    for round_num in sorted(ordered_rollouts["round"].unique().tolist()):
        eligible = outcome_with_round[outcome_with_round["round"] <= round_num]
        if eligible.empty:
            continue
        grouped = (
            eligible.groupby("task_key", as_index=False)
            .agg(
                best_possible_score=("result_value", "max"),
                worst_possible_score=("result_value", "min"),
            )
        )
        grouped["round"] = round_num
        comparison_records.extend(grouped.to_dict(orient="records"))
        candidate_slice = eligible[eligible["task_key"].isin(task_keys)][
            ["task_key", "round", "rollout_uid", "result_value"]
        ].copy()
        candidate_slice["round"] = round_num
        candidate_slice = candidate_slice.rename(
            columns={
                "rollout_uid": "candidate_rollout_uid",
                "result_value": "candidate_score",
            }
        )
        candidate_records.extend(candidate_slice.to_dict(orient="records"))

    selection_vs_possible = selection_scores.merge(
        pd.DataFrame(comparison_records),
        on=["task_key", "round"],
        how="left",
    )
    selection_vs_possible = selection_vs_possible.sort_values(["task_key", "round"]).reset_index(drop=True)
    candidate_scores_df = pd.DataFrame(candidate_records).sort_values(["task_key", "round", "candidate_rollout_uid"]).reset_index(drop=True)
    return bbon_with_round1, selection_scores, selection_vs_possible, candidate_scores_df


def build_aggregate_rss(memory_sample_df: pd.DataFrame) -> pd.DataFrame:
    if memory_sample_df.empty:
        return pd.DataFrame()
    df = memory_sample_df.dropna(subset=["timestamp_unix_sec", "rss_mb"]).copy()
    if df.empty:
        return pd.DataFrame()
    df = df.sort_values(["run_name", "rollout_num", "timestamp_unix_sec"]).reset_index(drop=True)
    df["elapsed_min"] = (
        df["timestamp_unix_sec"]
        - df.groupby(["run_root", "rollout"])["timestamp_unix_sec"].transform("min")
    ) / 60.0
    df["elapsed_min_bin"] = df["elapsed_min"].round().astype(int)
    agg = (
        df.groupby("elapsed_min_bin", as_index=False)
        .agg(
            sample_count=("rss_mb", "count"),
            mean_rss_mb=("rss_mb", "mean"),
            median_rss_mb=("rss_mb", "median"),
            min_rss_mb=("rss_mb", "min"),
            max_rss_mb=("rss_mb", "max"),
            sum_rss_mb=("rss_mb", "sum"),
        )
    )
    return agg.sort_values("elapsed_min_bin").reset_index(drop=True)


def build_reset_events(
    memory_task_df: pd.DataFrame,
    latency_task_df: pd.DataFrame,
    memory_sample_df: pd.DataFrame,
) -> pd.DataFrame:
    if memory_task_df.empty or latency_task_df.empty or memory_sample_df.empty:
        return pd.DataFrame()

    first_samples = (
        memory_sample_df.dropna(subset=["timestamp_unix_sec", "rss_mb"])
        .sort_values(["run_root", "rollout", "task_key", "timestamp_unix_sec"])
        .groupby(["run_root", "rollout", "observation_type", "model", "task_key"], as_index=False)
        .first()
        .rename(
            columns={
                "timestamp_unix_sec": "first_sample_unix_sec",
                "rss_mb": "initial_rss_mb",
                "timestamp_iso": "first_sample_iso",
            }
        )
    )

    reset_df = latency_task_df.merge(
        memory_task_df[
            ["run_root", "run_name", "run_short", "rollout", "rollout_num", "rollout_uid", "observation_type", "model", "task_key", "task_start_iso"]
        ],
        on=["run_root", "run_name", "run_short", "rollout", "rollout_num", "rollout_uid", "observation_type", "model", "task_key"],
        how="left",
    ).merge(
        first_samples[
            ["run_root", "rollout", "observation_type", "model", "task_key", "first_sample_iso", "first_sample_unix_sec", "initial_rss_mb"]
        ],
        on=["run_root", "rollout", "observation_type", "model", "task_key"],
        how="left",
    )

    reset_df["task_start_unix_sec"] = pd.to_datetime(reset_df["task_start_iso"], utc=True, errors="coerce").astype("int64") / 1e9
    reset_df.loc[reset_df["task_start_iso"].isna(), "task_start_unix_sec"] = np.nan
    reset_df = reset_df.sort_values(["run_name", "rollout_num", "task_start_unix_sec"]).reset_index(drop=True)
    reset_df["rollout_elapsed_min"] = (
        reset_df["task_start_unix_sec"]
        - reset_df.groupby(["run_root", "rollout"])["task_start_unix_sec"].transform("min")
    ) / 60.0
    reset_df["task_sequence_in_rollout"] = (
        reset_df.groupby(["run_root", "rollout"])["task_start_unix_sec"].rank(method="first").astype("Int64")
    )
    return reset_df


def merge_profile_with_outcomes(
    outcome_df: pd.DataFrame,
    memory_task_df: pd.DataFrame,
    latency_task_df: pd.DataFrame,
) -> pd.DataFrame:
    merged = outcome_df.copy()
    if not memory_task_df.empty:
        merged = merged.merge(
            memory_task_df[
                [
                    "run_root",
                    "rollout",
                    "observation_type",
                    "model",
                    "task_key",
                    "rss_avg_mb",
                    "rss_max_mb",
                    "vms_avg_mb",
                    "vms_max_mb",
                    "sample_count",
                    "status",
                ]
            ].rename(columns={"status": "memory_status"}),
            on=["run_root", "rollout", "observation_type", "model", "task_key"],
            how="left",
        )
    if not latency_task_df.empty:
        merged = merged.merge(
            latency_task_df[
                [
                    "run_root",
                    "rollout",
                    "observation_type",
                    "model",
                    "task_key",
                    "status",
                    "task_end_to_end_latency_sec",
                    "vm_reset_startup_latency_sec",
                    "warmup_total_latency_sec",
                    "step_count",
                    "step_avg_latency_sec",
                    "action_count",
                    "action_avg_latency_sec",
                ]
            ].rename(columns={"status": "latency_status"}),
            on=["run_root", "rollout", "observation_type", "model", "task_key"],
            how="left",
        )
    return merged


def save_csv(df: pd.DataFrame, path: Path) -> None:
    if df.empty:
        path.write_text("", encoding="utf-8")
    else:
        df.to_csv(path, index=False)


def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")


def save_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_rollout_totals(rollout_summary_df: pd.DataFrame, output_path: Path) -> None:
    if rollout_summary_df.empty:
        return
    df = rollout_summary_df.sort_values(["condition", "run_name", "rollout_num"]).copy()
    plt.figure(figsize=(18, 8))
    sns.barplot(data=df, x="rollout_uid", y="total_score", hue="condition")
    plt.title("Rollout Total Score by Condition")
    plt.xlabel("Rollout")
    plt.ylabel("Total task score")
    plt.xticks(rotation=60, ha="right")
    plt.legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_figure(output_path)


def plot_condition_summary(condition_df: pd.DataFrame, output_path: Path) -> None:
    if condition_df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    sns.barplot(data=condition_df, x="condition", y="mean_rollout_total", ax=axes[0], hue="condition", legend=False)
    axes[0].set_title("Mean rollout total")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Score")

    sns.barplot(data=condition_df, x="condition", y="mean_task_score", ax=axes[1], hue="condition", legend=False)
    axes[1].set_title("Mean task score")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Score")

    sns.barplot(data=condition_df, x="condition", y="unique_tasks", ax=axes[2], hue="condition", legend=False)
    axes[2].set_title("Unique tasks observed")
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Tasks")

    fig.suptitle("Condition-level Summary", y=1.03)
    save_figure(output_path)


def plot_heatmap(
    pivot_df: pd.DataFrame,
    output_path: Path,
    title: str,
    cmap: str,
    fmt: str = ".2f",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    if pivot_df.empty:
        return
    plt.figure(figsize=(max(10, 2 + 2.5 * len(pivot_df.columns)), max(6, 0.55 * len(pivot_df.index))))
    sns.heatmap(pivot_df, annot=True, fmt=fmt, cmap=cmap, linewidths=0.5, vmin=vmin, vmax=vmax)
    plt.title(title)
    plt.xlabel("Condition")
    plt.ylabel("Task")
    save_figure(output_path)


def plot_memory_rollouts(memory_rollout_df: pd.DataFrame, output_path: Path) -> None:
    if memory_rollout_df.empty:
        return
    df = memory_rollout_df.sort_values(["condition", "run_name", "rollout_num"]).copy()
    fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
    sns.barplot(data=df, x="rollout_uid", y="peak_rss_mb", hue="condition", ax=axes[0])
    axes[0].set_title("Peak RSS by rollout")
    axes[0].set_ylabel("MB")
    axes[0].legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")

    sns.barplot(data=df, x="rollout_uid", y="avg_vms_mb", hue="condition", ax=axes[1])
    axes[1].set_title("Average VMS by rollout")
    axes[1].set_ylabel("MB")
    axes[1].set_xlabel("Rollout")
    axes[1].tick_params(axis="x", rotation=60)
    axes[1].legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.suptitle("Memory Profiling Summary", y=1.02)
    save_figure(output_path)


def plot_latency_rollouts(latency_rollout_df: pd.DataFrame, output_path: Path) -> None:
    if latency_rollout_df.empty:
        return
    df = latency_rollout_df.sort_values(["condition", "run_name", "rollout_num"]).copy()
    fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
    sns.barplot(data=df, x="rollout_uid", y="run_wall_latency_sec", hue="condition", ax=axes[0])
    axes[0].set_title("Run wall latency by rollout")
    axes[0].set_ylabel("Seconds")
    axes[0].legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")

    sns.barplot(data=df, x="rollout_uid", y="task_latency_avg_sec", hue="condition", ax=axes[1])
    axes[1].set_title("Average task end-to-end latency by rollout")
    axes[1].set_ylabel("Seconds")
    axes[1].set_xlabel("Rollout")
    axes[1].tick_params(axis="x", rotation=60)
    axes[1].legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.suptitle("Latency Profiling Summary", y=1.02)
    save_figure(output_path)


def plot_task_memory_latency(profiled_outcomes_df: pd.DataFrame, output_path: Path) -> None:
    if profiled_outcomes_df.empty:
        return
    agg = (
        profiled_outcomes_df.groupby(["task_key", "domain"], dropna=False)
        .agg(
            mean_score=("result_value", "mean"),
            avg_peak_rss_mb=("rss_max_mb", "mean"),
            avg_task_latency_sec=("task_end_to_end_latency_sec", "mean"),
            rollout_count=("rollout_uid", "nunique"),
        )
        .reset_index()
    )
    agg = agg.dropna(subset=["avg_peak_rss_mb", "avg_task_latency_sec"])
    if agg.empty:
        return
    plt.figure(figsize=(14, 10))
    sns.scatterplot(
        data=agg,
        x="avg_peak_rss_mb",
        y="avg_task_latency_sec",
        hue="domain",
        size="mean_score",
        sizes=(80, 500),
    )
    for _, row in agg.iterrows():
        label = row["task_key"].split("/")[-1][:8]
        plt.text(row["avg_peak_rss_mb"] + 5, row["avg_task_latency_sec"] + 5, label, fontsize=8)
    plt.title("Task-level Average Peak RSS vs End-to-End Latency")
    plt.xlabel("Average peak RSS (MB)")
    plt.ylabel("Average task latency (sec)")
    save_figure(output_path)


def plot_rss_over_time(memory_sample_df: pd.DataFrame, output_path: Path) -> None:
    if memory_sample_df.empty:
        return
    df = memory_sample_df.dropna(subset=["timestamp_unix_sec", "rss_mb"]).copy()
    if df.empty:
        return
    df = df.sort_values(["run_name", "rollout_num", "timestamp_unix_sec"]).reset_index(drop=True)
    df["elapsed_min"] = (
        df["timestamp_unix_sec"]
        - df.groupby(["run_root", "rollout"])["timestamp_unix_sec"].transform("min")
    ) / 60.0

    run_names = df["run_name"].dropna().unique().tolist()
    fig, axes = plt.subplots(len(run_names), 1, figsize=(16, 5 * len(run_names)), sharex=False)
    if len(run_names) == 1:
        axes = [axes]

    palette = sns.color_palette("tab20", n_colors=max(3, df["rollout_uid"].nunique()))
    color_by_rollout = {
        rollout_uid: palette[idx % len(palette)]
        for idx, rollout_uid in enumerate(sorted(df["rollout_uid"].unique()))
    }

    for ax, run_name in zip(axes, run_names):
        run_df = df[df["run_name"] == run_name]
        for rollout_uid, rollout_df in run_df.groupby("rollout_uid", sort=True):
            ax.plot(
                rollout_df["elapsed_min"],
                rollout_df["rss_mb"],
                label=rollout_uid.split("/")[-1],
                linewidth=1.5,
                alpha=0.85,
                color=color_by_rollout[rollout_uid],
            )
        ax.set_title(f"RSS over time: {run_name}")
        ax.set_xlabel("Elapsed time from rollout start (minutes)")
        ax.set_ylabel("RSS (MB)")
        ax.legend(title="Rollout", ncol=5, fontsize=8, title_fontsize=9, loc="upper left")

    fig.suptitle("RSS Memory Usage with Respect to Time", y=1.01)
    save_figure(output_path)


def plot_bbon_round_scores(bbon_round_df: pd.DataFrame, output_path: Path) -> None:
    if bbon_round_df.empty:
        return
    df = bbon_round_df.sort_values("round")
    plt.figure(figsize=(12, 7))
    plt.plot(df["round"], df["actual_score"], marker="o", label="Actual score")
    plt.plot(df["round"], df["expected_value"], marker="o", label="Expected value")
    plt.plot(df["round"], df["optimal"], marker="o", label="Optimal")
    plt.plot(df["round"], df["minimum"], marker="o", label="Minimum")
    plt.title("BBON Score Progression by Round")
    plt.xlabel("BoN round")
    plt.ylabel("Score")
    plt.xticks(df["round"])
    plt.legend()
    save_figure(output_path)


def plot_bbon_selection_frequency(selection_df: pd.DataFrame, output_path: Path) -> None:
    if selection_df.empty:
        return
    all_rounds = (
        selection_df.groupby("selected_rollout_uid", dropna=False)
        .size()
        .reset_index(name="selection_count")
        .query("selected_rollout_uid != ''")
        .sort_values("selection_count", ascending=False)
    )
    final_round = selection_df[selection_df["round"] == selection_df["round"].max()]
    final_round = (
        final_round.groupby("selected_rollout_uid", dropna=False)
        .size()
        .reset_index(name="final_round_count")
        .query("selected_rollout_uid != ''")
    )
    merged = all_rounds.merge(final_round, on="selected_rollout_uid", how="left").fillna(0)
    if merged.empty:
        return
    merged = merged.sort_values("selection_count", ascending=False)
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    sns.barplot(data=merged, x="selected_rollout_uid", y="selection_count", ax=axes[0], color="#2b6cb0")
    axes[0].set_title("Selections across all BBON rounds")
    axes[0].set_ylabel("Selections")

    sns.barplot(data=merged, x="selected_rollout_uid", y="final_round_count", ax=axes[1], color="#c05621")
    axes[1].set_title("Selections in final BBON round")
    axes[1].set_ylabel("Selections")
    axes[1].set_xlabel("Selected rollout")
    axes[1].tick_params(axis="x", rotation=60)
    save_figure(output_path)


def plot_bbon_per_task_lines(
    selection_scores_df: pd.DataFrame,
    candidate_scores_df: pd.DataFrame,
    output_path: Path,
) -> None:
    if selection_scores_df.empty:
        return
    df = selection_scores_df.sort_values(["task_key", "round"]).copy()
    task_keys = sorted(df["task_key"].dropna().unique().tolist())
    if not task_keys:
        return

    cols = 2
    rows = math.ceil(len(task_keys) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.5 * rows), sharex=True, sharey=True)
    axes = np.array(axes).reshape(-1)

    for ax, task_key in zip(axes, task_keys):
        task_df = df[df["task_key"] == task_key]
        task_candidates = candidate_scores_df[candidate_scores_df["task_key"] == task_key].copy()
        if not task_candidates.empty:
            task_candidates = task_candidates.sort_values(["round", "candidate_rollout_uid"]).reset_index(drop=True)
            task_candidates["jitter"] = (
                task_candidates.groupby("round").cumcount() - (task_candidates.groupby("round")["round"].transform("count") - 1) / 2.0
            ) * 0.035
            ax.scatter(
                task_candidates["round"] + task_candidates["jitter"],
                task_candidates["candidate_score"],
                s=42,
                color="#94a3b8",
                alpha=0.48,
                linewidths=0,
                label="Available options",
                zorder=2,
            )
        ax.plot(
            task_df["round"],
            task_df["best_possible_score"],
            linestyle="--",
            linewidth=1.8,
            color="#2f855a",
            label="Best possible",
            zorder=3,
        )
        ax.plot(
            task_df["round"],
            task_df["worst_possible_score"],
            linestyle="--",
            linewidth=1.8,
            color="#c53030",
            label="Worst possible",
            zorder=3,
        )
        ax.plot(
            task_df["round"],
            task_df["selected_score"],
            marker="o",
            linewidth=2,
            color="#2b6cb0",
            label="BBON selected",
            zorder=4,
        )
        ax.set_title(task_key)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks(sorted(task_df["round"].unique()))
        ax.grid(True, alpha=0.3)
        for _, row in task_df.iterrows():
            ax.text(
                row["round"],
                row["selected_score"] + 0.035,
                f"{row['selected_score']:.2f}",
                fontsize=8,
                ha="center",
            )

    for ax in axes[len(task_keys):]:
        ax.axis("off")

    for ax in axes[: len(task_keys)]:
        ax.set_xlabel("BBON round (n)")
        ax.set_ylabel("Selected score")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Per-task BBON selected score by round", y=1.02)
    save_figure(output_path)


def plot_aggregate_rss(aggregate_rss_df: pd.DataFrame, output_path: Path) -> None:
    if aggregate_rss_df.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    axes[0].plot(aggregate_rss_df["elapsed_min_bin"], aggregate_rss_df["mean_rss_mb"], color="#2b6cb0", linewidth=2)
    axes[0].fill_between(
        aggregate_rss_df["elapsed_min_bin"],
        aggregate_rss_df["min_rss_mb"],
        aggregate_rss_df["max_rss_mb"],
        color="#90cdf4",
        alpha=0.3,
        label="Min-Max range",
    )
    axes[0].set_title("Aggregate RSS across all trajectories")
    axes[0].set_ylabel("Mean RSS (MB)")
    axes[0].legend(loc="upper left")

    axes[1].plot(aggregate_rss_df["elapsed_min_bin"], aggregate_rss_df["sum_rss_mb"], color="#c05621", linewidth=2)
    axes[1].set_title("Summed RSS across all trajectories")
    axes[1].set_xlabel("Elapsed time bin (minutes from rollout start)")
    axes[1].set_ylabel("Summed RSS (MB)")

    fig.suptitle("Aggregated RSS Memory Usage", y=1.02)
    save_figure(output_path)


def plot_reset_events(reset_df: pd.DataFrame, output_path: Path) -> None:
    if reset_df.empty:
        return
    df = reset_df.dropna(subset=["rollout_elapsed_min", "initial_rss_mb", "vm_reset_startup_latency_sec"]).copy()
    if df.empty:
        return

    run_names = df["run_name"].dropna().unique().tolist()
    fig, axes = plt.subplots(len(run_names), 1, figsize=(16, 5 * len(run_names)), sharex=False)
    if len(run_names) == 1:
        axes = [axes]

    for ax, run_name in zip(axes, run_names):
        run_df = df[df["run_name"] == run_name]
        scatter = ax.scatter(
            run_df["rollout_elapsed_min"],
            run_df["initial_rss_mb"],
            c=run_df["vm_reset_startup_latency_sec"],
            cmap="viridis",
            s=55,
            alpha=0.85,
        )
        ax.set_title(f"Reset events: {run_name}")
        ax.set_xlabel("Elapsed minutes within rollout when task starts")
        ax.set_ylabel("Initial RSS after reset (MB)")
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("VM reset startup latency (sec)")

    fig.suptitle("Reset-to-snapshot events: timing and post-reset memory", y=1.02)
    save_figure(output_path)


def write_summary_json(
    output_path: Path,
    run_inventory_df: pd.DataFrame,
    rollout_summary_df: pd.DataFrame,
    condition_df: pd.DataFrame,
    bbon_round_df: pd.DataFrame,
) -> None:
    payload = {
        "run_roots": run_inventory_df["run_root"].tolist() if not run_inventory_df.empty else [],
        "run_count": int(len(run_inventory_df)),
        "rollout_summary_rows": int(len(rollout_summary_df)),
        "condition_count": int(len(condition_df)),
        "bbon_round_count": int(len(bbon_round_df)),
    }
    if not condition_df.empty:
        payload["conditions"] = condition_df["condition"].tolist()
    if not rollout_summary_df.empty:
        payload["rollout_total_score_stats"] = {
            "min": safe_float(rollout_summary_df["total_score"].min()),
            "mean": safe_float(rollout_summary_df["total_score"].mean()),
            "max": safe_float(rollout_summary_df["total_score"].max()),
        }
    if not bbon_round_df.empty:
        payload["bbon_final_round"] = bbon_round_df.sort_values("round").tail(1).to_dict(orient="records")[0]
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_report_markdown(
    output_dir: Path,
    run_roots: list[Path],
    bbon_dir: Path,
    existing_profiling_plots_dir: Path,
    run_inventory_df: pd.DataFrame,
    condition_df: pd.DataFrame,
    rollout_summary_df: pd.DataFrame,
    task_condition_df: pd.DataFrame,
    failure_summary_df: pd.DataFrame,
    rollout_failure_df: pd.DataFrame,
    bbon_plot_df: pd.DataFrame,
    bbon_selection_scores_df: pd.DataFrame,
    aggregate_rss_df: pd.DataFrame,
    reset_events_df: pd.DataFrame,
    memory_rollout_df: pd.DataFrame,
    memory_sample_df: pd.DataFrame,
    latency_rollout_df: pd.DataFrame,
    bbon_round_df: pd.DataFrame,
    latest_logs_df: pd.DataFrame,
) -> str:
    chart_dir = output_dir / "plots"
    data_dir = output_dir / "data"

    missing_run_roots = run_inventory_df[run_inventory_df["discovered_outcome_records"] == 0][
        ["run_name", "configured_condition", "latest_log_errors"]
    ].copy()

    report_lines = [
        "# OSWorld Canonical Results Report",
        "",
        "This report is generated directly from the canonical result roots, profiling files, run configs, rollout logs, and existing BBON outputs. The emphasis is on aggregation and normalization of source data rather than interpretation.",
        "",
        "## Canonical Inputs",
        "",
        "### Run Roots",
    ]
    report_lines.extend(f"- {canonical_link(path)}" for path in run_roots)
    report_lines.extend(
        [
            "",
            "### BBON Outputs",
            f"- {canonical_link(bbon_dir)}",
            "",
            "### Existing Profiling Plot Directory",
            f"- {canonical_link(existing_profiling_plots_dir)}",
            "",
            "## Generated Artifacts",
            "",
            f"- Report directory: [{output_dir.name}]({output_dir.as_posix()})",
            f"- Normalized CSVs: [data]({data_dir.as_posix()})",
            f"- Plots: [plots]({chart_dir.as_posix()})",
            f"- Summary JSON: [summary_snapshot.json]({(output_dir / 'summary_snapshot.json').as_posix()})",
            "",
            "## Run Inventory",
            "",
            markdown_table(
                run_inventory_df[
                    [
                        "run_name",
                        "configured_condition",
                        "rollout_count",
                        "discovered_conditions",
                        "discovered_outcome_records",
                        "discovered_unique_tasks",
                        "latest_log_errors",
                    ]
                ],
                digits=3,
            ),
            "",
            "## Condition Summary",
            "",
            markdown_table(
                condition_df[
                    [
                        "condition",
                        "rollouts_with_outcomes",
                        "unique_tasks",
                        "outcome_records",
                        "mean_task_score",
                        "mean_rollout_total",
                        "nonzero_task_rate",
                    ]
                ]
                if not condition_df.empty
                else pd.DataFrame(),
                digits=3,
            ),
            "",
            "## Failure Summary",
            "",
            markdown_table(failure_summary_df, digits=3),
            "",
            markdown_table(
                rollout_failure_df[
                    ["rollout_uid", "planned_tasks", "successful_tasks", "failed_tasks", "task_latency_avg_sec"]
                ]
                if not rollout_failure_df.empty
                else pd.DataFrame(),
                digits=3,
            ),
            "",
            "## Profiling Coverage",
            "",
            markdown_table(
                pd.DataFrame(
                    [
                        {
                            "table": "memory_rollout_summary",
                            "rows": len(memory_rollout_df),
                            "conditions": ",".join(sorted(memory_rollout_df["condition"].dropna().unique()))
                            if not memory_rollout_df.empty
                            else "",
                        },
                        {
                            "table": "latency_rollout_summary",
                            "rows": len(latency_rollout_df),
                            "conditions": ",".join(sorted(latency_rollout_df["condition"].dropna().unique()))
                            if not latency_rollout_df.empty
                            else "",
                        },
                        {
                            "table": "memory_rss_timeseries",
                            "rows": len(memory_sample_df),
                            "conditions": ",".join(sorted(memory_sample_df["condition"].dropna().unique()))
                            if not memory_sample_df.empty
                            else "",
                        },
                        {
                            "table": "aggregate_rss_bins",
                            "rows": len(aggregate_rss_df),
                            "conditions": ",".join(sorted(memory_sample_df["condition"].dropna().unique()))
                            if not memory_sample_df.empty
                            else "",
                        },
                        {
                            "table": "reset_events",
                            "rows": len(reset_events_df),
                            "conditions": ",".join(sorted(reset_events_df["condition"].dropna().unique()))
                            if not reset_events_df.empty
                            else "",
                        },
                    ]
                ),
                digits=3,
            ),
            "",
            "## BBON Round Summary",
            "",
            markdown_table(
                bbon_plot_df[
                    ["round", "task_count", "minimum", "expected_value", "optimal", "actual_score", "gain", "maximum_gain"]
                ]
                if not bbon_plot_df.empty
                else pd.DataFrame(),
                digits=3,
            ),
            "",
            "## BBON Per-task Selection Coverage",
            "",
            markdown_table(
                pd.DataFrame(
                    [
                        {
                            "table": "bbon_per_task_selected_scores",
                            "rows": len(bbon_selection_scores_df),
                            "unique_tasks": bbon_selection_scores_df["task_key"].nunique()
                            if not bbon_selection_scores_df.empty
                            else 0,
                            "rounds": ",".join(str(int(x)) for x in sorted(bbon_selection_scores_df["round"].dropna().unique()))
                            if not bbon_selection_scores_df.empty
                            else "",
                        }
                    ]
                ),
                digits=3,
            ),
            "",
            "## Sparse / Incomplete Runs",
            "",
            markdown_table(missing_run_roots if not missing_run_roots.empty else pd.DataFrame(), digits=3),
            "",
            "## Chart Gallery",
            "",
            "### Rollout Totals",
            f"![Rollout totals](plots/01_rollout_total_scores.png)",
            "",
            "### Condition Summary",
            f"![Condition summary](plots/02_condition_summary.png)",
            "",
            "### Task Mean Score Heatmap",
            f"![Task mean score heatmap](plots/03_task_mean_score_heatmap.png)",
            "",
            "### Task Coverage Heatmap",
            f"![Task coverage heatmap](plots/04_task_coverage_heatmap.png)",
            "",
            "### Memory Profiling Summary",
            f"![Memory profiling summary](plots/05_memory_rollout_summary.png)",
            "",
            "### Latency Profiling Summary",
            f"![Latency profiling summary](plots/06_latency_rollout_summary.png)",
            "",
            "### Task Memory vs Latency",
            f"![Task memory vs latency](plots/07_task_memory_vs_latency.png)",
            "",
            "### RSS Over Time",
            f"![RSS over time](plots/10_rss_over_time.png)",
            "",
            "### BBON Score Progression",
            f"![BBON round scores](plots/08_bbon_round_progression.png)",
            "",
            "### BBON Selection Frequency",
            f"![BBON selection frequency](plots/09_bbon_selection_frequency.png)",
            "",
            "### BBON Per-task Comparison",
            f"![BBON per-task comparison](plots/11_bbon_per_task_comparison.png)",
            "",
            "### Aggregate RSS",
            f"![Aggregate RSS](plots/12_aggregate_rss_over_time.png)",
            "",
            "### Reset Events",
            f"![Reset events](plots/13_reset_events.png)",
            "",
            "## Notes",
            "",
            "- Outcome aggregation uses only `rollout_*/pyautogui/...` directories for task results.",
            "- Profiling aggregation uses `rollout_*/memory/...` and `rollout_*/latency/...` in parallel, without mixing them into BBON outcome discovery.",
            "- The `n=1` BBON point is synthesized from the first rollout in the ordered results-dir list used for this report.",
            "- The full normalized tables live under the generated `data/` directory and are the source for the charts above.",
        ]
    )

    if not task_condition_df.empty:
        top_tasks = (
            task_condition_df.groupby("task_key", as_index=False)["rollout_count"].sum().sort_values("rollout_count", ascending=False)
        )
        report_lines.extend(
            [
                "",
                "## Most-Observed Tasks",
                "",
                markdown_table(top_tasks.head(15), digits=3),
            ]
        )

    if not rollout_summary_df.empty:
        best_rollouts = rollout_summary_df.sort_values("total_score", ascending=False).head(10)
        report_lines.extend(
            [
                "",
                "## Highest Total-Score Rollouts",
                "",
                markdown_table(
                    best_rollouts[
                        ["rollout_uid", "condition", "task_records", "total_score", "mean_task_score"]
                    ],
                    digits=3,
                ),
            ]
        )

    if not latest_logs_df.empty:
        error_counts = Counter(
            line for line in latest_logs_df["terminal_error"].fillna("").tolist() if line
        )
        if error_counts:
            error_df = pd.DataFrame(
                [{"terminal_error": key, "count": value} for key, value in error_counts.items()]
            ).sort_values("count", ascending=False)
            report_lines.extend(
                [
                    "",
                    "## Terminal Error Counts From Latest Rollout Logs",
                    "",
                    markdown_table(error_df, digits=3),
                ]
            )

    return "\n".join(report_lines) + "\n"


def main() -> None:
    args = parse_args()
    run_roots = [Path(path) for path in (args.run_roots or [str(path) for path in DEFAULT_RUN_ROOTS])]
    bbon_dir = Path(args.bbon_dir)
    existing_profiling_plots_dir = Path(args.existing_profiling_plots_dir)
    output_dir = ensure_dir(Path(args.output_dir))
    data_dir = ensure_dir(output_dir / "data")
    plot_dir = ensure_dir(output_dir / "plots")

    set_plot_style()

    run_meta_records = [scan_run_metadata(run_root) for run_root in run_roots]
    latest_logs_df = build_latest_log_table(run_meta_records)

    outcome_records: list[dict] = []
    memory_rollout_records: list[dict] = []
    memory_task_records: list[dict] = []
    memory_sample_records: list[dict] = []
    latency_rollout_records: list[dict] = []
    latency_task_records: list[dict] = []

    for run_root in run_roots:
        outcome_records.extend(collect_outcome_records(run_root))
        mr, mt, ms = collect_memory_records(run_root)
        lr, lt = collect_latency_records(run_root)
        memory_rollout_records.extend(mr)
        memory_task_records.extend(mt)
        memory_sample_records.extend(ms)
        latency_rollout_records.extend(lr)
        latency_task_records.extend(lt)

    bbon_round_records, bbon_selection_records = collect_bbon_records(bbon_dir)

    outcome_df = pd.DataFrame(outcome_records)
    if not outcome_df.empty:
        outcome_df = outcome_df.sort_values(["condition", "run_name", "rollout_num", "task_key"]).reset_index(drop=True)

    memory_rollout_df = pd.DataFrame(memory_rollout_records)
    memory_task_df = pd.DataFrame(memory_task_records)
    memory_sample_df = pd.DataFrame(memory_sample_records)
    latency_rollout_df = pd.DataFrame(latency_rollout_records)
    latency_task_df = pd.DataFrame(latency_task_records)
    bbon_round_df = pd.DataFrame(bbon_round_records).sort_values("round").reset_index(drop=True)
    bbon_selection_df = pd.DataFrame(bbon_selection_records).sort_values(["round", "task_key"]).reset_index(drop=True)

    run_inventory_df = build_run_inventory(run_meta_records, outcome_df, latest_logs_df)
    rollout_summary_df = build_rollout_summary(outcome_df, latest_logs_df)
    condition_df = build_condition_summary(outcome_df, rollout_summary_df)
    failure_summary_df, rollout_failure_df = build_failure_summary(
        run_inventory_df, rollout_summary_df, latency_rollout_df
    )
    task_condition_df = build_task_condition_summary(outcome_df)
    task_mean_heatmap = prepare_heatmap_table(task_condition_df, "mean_score")
    task_coverage_heatmap = prepare_heatmap_table(task_condition_df, "rollout_count")
    profiled_outcomes_df = merge_profile_with_outcomes(outcome_df, memory_task_df, latency_task_df)
    (
        bbon_plot_df,
        bbon_selection_scores_df,
        bbon_selection_comparison_df,
        bbon_candidate_scores_df,
    ) = build_bbon_with_round1(
        bbon_round_df, bbon_selection_df, outcome_df, run_roots
    )
    aggregate_rss_df = build_aggregate_rss(memory_sample_df)
    reset_events_df = build_reset_events(memory_task_df, latency_task_df, memory_sample_df)

    save_csv(run_inventory_df, data_dir / "runs.csv")
    save_csv(latest_logs_df, data_dir / "latest_rollout_logs.csv")
    save_csv(outcome_df, data_dir / "outcome_records.csv")
    save_csv(rollout_summary_df, data_dir / "rollout_summary.csv")
    save_csv(condition_df, data_dir / "condition_summary.csv")
    save_csv(failure_summary_df, data_dir / "failure_summary.csv")
    save_csv(rollout_failure_df, data_dir / "rollout_failures.csv")
    save_csv(task_condition_df, data_dir / "task_condition_summary.csv")
    save_csv(task_mean_heatmap.reset_index(), data_dir / "task_mean_score_matrix.csv")
    save_csv(task_coverage_heatmap.reset_index(), data_dir / "task_coverage_matrix.csv")
    save_csv(memory_rollout_df, data_dir / "profiling_memory_rollout_summary.csv")
    save_csv(memory_task_df, data_dir / "profiling_memory_task_metrics.csv")
    save_csv(memory_sample_df, data_dir / "memory_rss_timeseries.csv")
    save_csv(latency_rollout_df, data_dir / "profiling_latency_rollout_summary.csv")
    save_csv(latency_task_df, data_dir / "profiling_latency_task_metrics.csv")
    save_csv(profiled_outcomes_df, data_dir / "profiled_outcomes_merged.csv")
    save_csv(bbon_round_df, data_dir / "bbon_round_scores.csv")
    save_csv(bbon_plot_df, data_dir / "bbon_round_scores_with_n1.csv")
    save_csv(bbon_selection_df, data_dir / "bbon_task_selections.csv")
    save_csv(bbon_selection_scores_df, data_dir / "bbon_per_task_selected_scores.csv")
    save_csv(bbon_selection_comparison_df, data_dir / "bbon_per_task_selected_vs_possible.csv")
    save_csv(bbon_candidate_scores_df, data_dir / "bbon_per_task_candidate_scores.csv")
    save_csv(aggregate_rss_df, data_dir / "aggregate_rss_over_time.csv")
    save_csv(reset_events_df, data_dir / "reset_events.csv")

    plot_rollout_totals(rollout_summary_df, plot_dir / "01_rollout_total_scores.png")
    plot_condition_summary(condition_df, plot_dir / "02_condition_summary.png")
    plot_heatmap(
        task_mean_heatmap,
        plot_dir / "03_task_mean_score_heatmap.png",
        title="Mean Task Score by Condition",
        cmap="YlGnBu",
        fmt=".2f",
        vmin=0.0,
        vmax=1.0,
    )
    plot_heatmap(
        task_coverage_heatmap,
        plot_dir / "04_task_coverage_heatmap.png",
        title="Observed Rollout Count by Task and Condition",
        cmap="Blues",
        fmt=".0f",
    )
    plot_memory_rollouts(memory_rollout_df, plot_dir / "05_memory_rollout_summary.png")
    plot_latency_rollouts(latency_rollout_df, plot_dir / "06_latency_rollout_summary.png")
    plot_task_memory_latency(profiled_outcomes_df, plot_dir / "07_task_memory_vs_latency.png")
    plot_bbon_round_scores(bbon_plot_df, plot_dir / "08_bbon_round_progression.png")
    plot_bbon_selection_frequency(bbon_selection_df, plot_dir / "09_bbon_selection_frequency.png")
    plot_rss_over_time(memory_sample_df, plot_dir / "10_rss_over_time.png")
    plot_bbon_per_task_lines(
        bbon_selection_comparison_df,
        bbon_candidate_scores_df,
        plot_dir / "11_bbon_per_task_comparison.png",
    )
    plot_aggregate_rss(aggregate_rss_df, plot_dir / "12_aggregate_rss_over_time.png")
    plot_reset_events(reset_events_df, plot_dir / "13_reset_events.png")

    write_summary_json(
        output_dir / "summary_snapshot.json",
        run_inventory_df,
        rollout_summary_df,
        condition_df,
        bbon_round_df,
    )

    report_text = build_report_markdown(
        output_dir=output_dir,
        run_roots=run_roots,
        bbon_dir=bbon_dir,
        existing_profiling_plots_dir=existing_profiling_plots_dir,
        run_inventory_df=run_inventory_df,
        condition_df=condition_df,
        rollout_summary_df=rollout_summary_df,
        task_condition_df=task_condition_df,
        failure_summary_df=failure_summary_df,
        rollout_failure_df=rollout_failure_df,
        bbon_plot_df=bbon_plot_df,
        bbon_selection_scores_df=bbon_selection_scores_df,
        aggregate_rss_df=aggregate_rss_df,
        reset_events_df=reset_events_df,
        memory_rollout_df=memory_rollout_df,
        memory_sample_df=memory_sample_df,
        latency_rollout_df=latency_rollout_df,
        bbon_round_df=bbon_round_df,
        latest_logs_df=latest_logs_df,
    )
    (output_dir / "REPORT.md").write_text(report_text, encoding="utf-8")

    print(f"Report written to: {(output_dir / 'REPORT.md').as_posix()}")
    print(f"CSV directory: {data_dir.as_posix()}")
    print(f"Plot directory: {plot_dir.as_posix()}")


if __name__ == "__main__":
    main()
