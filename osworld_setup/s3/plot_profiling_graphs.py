#!/usr/bin/env python3
"""Generate profiling graphs from OSWorld S3 memory profiling artifacts.

This script consumes `memory_metrics.json` files and produces:
1) RSS/VMS over elapsed time (per rollout)
2) Task duration bars (from profiled task start/end timestamps)
3) Per-task peak memory bars (RSS vs VMS)

Latency profiling is optional in the runner, but many runs were executed with
latency profiling disabled. This script always emits timing charts from memory
profiling timestamps and reports whether latency artifacts are present.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import matplotlib.pyplot as plt


ROLLOUT_RE = re.compile(r"rollout_(\d+)$")
ROLLOUT_SUFFIX_RE = re.compile(r"_(\d+)$")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))


@dataclass
class TaskRecord:
    run_label: str
    rollout_id: str
    task_id: str
    domain: str | None
    example_id: str | None
    status: str | None
    duration_sec: float | None
    sample_count: int | None
    peak_rss_mb: float | None
    peak_vms_mb: float | None
    avg_rss_mb: float | None
    avg_vms_mb: float | None
    file_path: str


def _as_float(v) -> float | None:
    try:
        return float(v)
    except Exception:
        return None


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts).timestamp()
    except Exception:
        return None


def _sample_ts(sample: dict) -> float | None:
    if "timestamp_unix_sec" in sample:
        return _as_float(sample.get("timestamp_unix_sec"))
    return _parse_iso(sample.get("timestamp_iso"))


def _duration_from_timestamps(payload: dict) -> float | None:
    t = payload.get("timestamps", {})
    t0 = _parse_iso(t.get("task_start_iso"))
    t1 = _parse_iso(t.get("task_end_iso"))
    if t0 is None or t1 is None:
        return None
    return max(0.0, t1 - t0)


def _label_for_rollout_dir(rollout_dir: str) -> str:
    name = os.path.basename(rollout_dir)
    m = ROLLOUT_RE.search(name)
    if m:
        return m.group(1)
    m = ROLLOUT_SUFFIX_RE.search(name)
    if m:
        return m.group(1)
    return name


def discover_rollout_dirs(run_input: str) -> list[str]:
    if os.path.isdir(run_input):
        rollout_dirs = sorted(
            d
            for d in glob.glob(os.path.join(run_input, "rollout_*"))
            if os.path.isdir(d) and ROLLOUT_RE.search(os.path.basename(d))
        )
        if rollout_dirs:
            return rollout_dirs
        if os.path.isdir(os.path.join(run_input, "memory")):
            return [run_input]
        raise RuntimeError(f"No rollout directories found under: {run_input}")

    rollout_dirs = sorted(
        d
        for d in glob.glob(f"{run_input}_*")
        if os.path.isdir(d) and not d.endswith("_logs")
    )
    if rollout_dirs:
        return rollout_dirs

    raise RuntimeError(f"Could not resolve run input: {run_input}")


def _infer_run_input_from_memory_file(memory_file: str) -> str | None:
    parts = memory_file.split(os.sep)
    if "memory" not in parts:
        return None

    mem_idx = len(parts) - 1 - parts[::-1].index("memory")
    if mem_idx == 0:
        return None

    rollout_dir = os.sep.join(parts[:mem_idx])
    rollout_name = os.path.basename(rollout_dir)
    parent_dir = os.path.dirname(rollout_dir)

    if ROLLOUT_RE.search(rollout_name):
        return parent_dir

    if ROLLOUT_SUFFIX_RE.search(rollout_name):
        return ROLLOUT_SUFFIX_RE.sub("", rollout_dir)

    return None


def autodiscover_latest_run_input(search_root: str = REPO_ROOT) -> str | None:
    memory_files = glob.glob(
        os.path.join(search_root, "**", "memory_metrics.json"),
        recursive=True,
    )
    if not memory_files:
        return None

    latest_mtime_by_run: dict[str, float] = {}
    for fp in memory_files:
        run_input = _infer_run_input_from_memory_file(fp)
        if not run_input:
            continue
        try:
            mtime = os.path.getmtime(fp)
        except OSError:
            continue
        prev = latest_mtime_by_run.get(run_input)
        if prev is None or mtime > prev:
            latest_mtime_by_run[run_input] = mtime

    if not latest_mtime_by_run:
        return None

    return max(latest_mtime_by_run.items(), key=lambda x: x[1])[0]


def output_dir_for_run(run_input: str, explicit_output_dir: str | None) -> str:
    if explicit_output_dir:
        return os.path.abspath(explicit_output_dir)

    if os.path.isdir(run_input):
        logs_dir = os.path.join(run_input, "rollout_logs")
        if os.path.isdir(logs_dir):
            return os.path.join(logs_dir, "profiling_plots")
        return os.path.join(run_input, "profiling_plots")

    logs_dir = f"{run_input}_logs"
    if os.path.isdir(logs_dir):
        return os.path.join(logs_dir, "profiling_plots")

    return os.path.join(os.path.dirname(os.path.abspath(run_input)), "profiling_plots")


def collect_memory_files(rollout_dirs: Iterable[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for rd in rollout_dirs:
        rid = _label_for_rollout_dir(rd)
        files = sorted(
            glob.glob(
                os.path.join(rd, "memory", "**", "memory_metrics.json"),
                recursive=True,
            )
        )
        for fp in files:
            out.append((rid, fp))
    return out


def has_latency_artifacts(rollout_dirs: Iterable[str]) -> bool:
    for rd in rollout_dirs:
        latency_run = glob.glob(
            os.path.join(rd, "latency", "**", "run_latency_summary.json"),
            recursive=True,
        )
        latency_task = glob.glob(
            os.path.join(rd, "latency", "**", "latency_metrics.json"),
            recursive=True,
        )
        if latency_run or latency_task:
            return True
    return False


def collect_data(
    run_label: str, rollout_dirs: list[str]
) -> tuple[
    dict[str, list[tuple[float, float | None, float | None]]],
    list[TaskRecord],
]:
    per_rollout_samples: dict[str, list[tuple[float, float | None, float | None]]] = {}
    task_records: list[TaskRecord] = []

    for rid, fp in collect_memory_files(rollout_dirs):
        with open(fp, "r", encoding="utf-8") as f:
            payload = json.load(f)

        dom = payload.get("domain")
        ex = payload.get("example_id")
        task_id = f"{dom}/{ex}" if dom and ex else os.path.basename(os.path.dirname(fp))
        mem_summary = payload.get("memory_summary", {})
        vms_summary = mem_summary.get("vms_mb", {})
        rss_summary = mem_summary.get("rss_mb", {})

        rec = TaskRecord(
            run_label=run_label,
            rollout_id=rid,
            task_id=task_id,
            domain=dom,
            example_id=ex,
            status=payload.get("status"),
            duration_sec=_duration_from_timestamps(payload),
            sample_count=payload.get("sample_count"),
            peak_rss_mb=_as_float(mem_summary.get("peak_rss_mb")),
            peak_vms_mb=_as_float(vms_summary.get("max")),
            avg_rss_mb=_as_float(rss_summary.get("avg")),
            avg_vms_mb=_as_float(vms_summary.get("avg")),
            file_path=fp,
        )
        task_records.append(rec)

        samples = per_rollout_samples.setdefault(rid, [])
        for sample in payload.get("samples", []):
            ts = _sample_ts(sample)
            if ts is None:
                continue
            samples.append((ts, _as_float(sample.get("rss_mb")), _as_float(sample.get("vms_mb"))))

    for rid in list(per_rollout_samples.keys()):
        pts = sorted(per_rollout_samples[rid], key=lambda x: x[0])
        if not pts:
            del per_rollout_samples[rid]
            continue
        t0 = pts[0][0]
        per_rollout_samples[rid] = [(ts - t0, rss, vms) for ts, rss, vms in pts]

    return per_rollout_samples, task_records


def _status_color(status: str | None) -> str:
    s = (status or "").lower()
    if s == "success":
        return "#2ca02c"
    if s == "failed":
        return "#d62728"
    return "#7f7f7f"


def plot_memory_timeseries(
    per_rollout_samples: dict[str, list[tuple[float, float | None, float | None]]],
    output_png: str,
    title: str,
) -> None:
    if not per_rollout_samples:
        raise RuntimeError("No rollout memory samples found.")

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    for rid, pts in sorted(per_rollout_samples.items(), key=lambda x: x[0]):
        xs = [p[0] for p in pts]
        rss = [p[1] for p in pts]
        vms = [p[2] for p in pts]
        axes[0].plot(xs, rss, linewidth=1.6, label=f"rollout_{rid}")
        axes[1].plot(xs, vms, linewidth=1.6, label=f"rollout_{rid}")

    axes[0].set_title(title)
    axes[0].set_ylabel("RSS (MB)")
    axes[1].set_ylabel("VMS (MB)")
    axes[1].set_xlabel("Elapsed Time (seconds, normalized per rollout)")
    axes[0].grid(alpha=0.3)
    axes[1].grid(alpha=0.3)
    axes[0].legend(loc="best")

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def plot_task_durations(records: list[TaskRecord], output_png: str, title: str) -> None:
    rows = [r for r in records if r.duration_sec is not None]
    if not rows:
        return

    rows.sort(key=lambda r: (r.duration_sec or 0.0), reverse=True)
    labels = [f"r{r.rollout_id}:{r.task_id}" for r in rows]
    values = [float(r.duration_sec) for r in rows]
    colors = [_status_color(r.status) for r in rows]

    fig_h = max(6, min(22, 0.28 * len(rows) + 2))
    fig, ax = plt.subplots(figsize=(16, fig_h))
    y = list(range(len(rows)))
    ax.barh(y, values, color=colors, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Duration (seconds)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def plot_task_peak_memory(records: list[TaskRecord], output_png: str, title: str) -> None:
    rows = [r for r in records if r.peak_rss_mb is not None or r.peak_vms_mb is not None]
    if not rows:
        return

    rows.sort(
        key=lambda r: max(r.peak_vms_mb or 0.0, r.peak_rss_mb or 0.0),
        reverse=True,
    )
    labels = [f"r{r.rollout_id}:{r.task_id}" for r in rows]
    rss = [r.peak_rss_mb or 0.0 for r in rows]
    vms = [r.peak_vms_mb or 0.0 for r in rows]

    x = list(range(len(rows)))
    bar_w = 0.42
    fig_h = max(6, min(16, 0.23 * len(rows) + 2))
    fig, ax = plt.subplots(figsize=(max(14, 0.45 * len(rows)), fig_h))
    ax.bar([i - bar_w / 2 for i in x], rss, width=bar_w, label="Peak RSS (MB)")
    ax.bar([i + bar_w / 2 for i in x], vms, width=bar_w, label="Peak VMS (MB)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=8)
    ax.set_ylabel("Memory (MB)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def write_task_csv(records: list[TaskRecord], output_csv: str) -> None:
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run_label",
                "rollout_id",
                "task_id",
                "status",
                "duration_sec",
                "sample_count",
                "peak_rss_mb",
                "peak_vms_mb",
                "avg_rss_mb",
                "avg_vms_mb",
                "file_path",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r.run_label,
                    r.rollout_id,
                    r.task_id,
                    r.status,
                    r.duration_sec,
                    r.sample_count,
                    r.peak_rss_mb,
                    r.peak_vms_mb,
                    r.avg_rss_mb,
                    r.avg_vms_mb,
                    r.file_path,
                ]
            )


def run_for_input(run_input: str, output_dir: str | None = None) -> None:
    rollout_dirs = discover_rollout_dirs(run_input)
    out_dir = output_dir_for_run(run_input, output_dir)
    os.makedirs(out_dir, exist_ok=True)

    run_label = os.path.basename(run_input.rstrip("/"))
    has_latency = has_latency_artifacts(rollout_dirs)
    per_rollout, records = collect_data(run_label, rollout_dirs)

    if not records:
        raise RuntimeError(f"No memory profiling records found for: {run_input}")

    write_task_csv(records, os.path.join(out_dir, "task_memory_metrics.csv"))
    plot_memory_timeseries(
        per_rollout,
        os.path.join(out_dir, "memory_timeseries_rss_vms.png"),
        f"Memory Over Time ({run_label})",
    )
    plot_task_durations(
        records,
        os.path.join(out_dir, "task_duration_seconds.png"),
        f"Task Durations from Profiling Timestamps ({run_label})",
    )
    plot_task_peak_memory(
        records,
        os.path.join(out_dir, "task_peak_memory_rss_vs_vms.png"),
        f"Per-Task Peak Memory by Type ({run_label})",
    )

    print(f"run_input={run_input}")
    print(f"output_dir={out_dir}")
    print(f"rollouts_detected={len(rollout_dirs)}")
    print(f"tasks_with_memory_records={len(records)}")
    print(f"latency_artifacts_present={has_latency}")
    if not has_latency:
        print("note=Latency profiling artifacts were not found; timing graph uses task start/end timestamps from memory profiling.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate memory/time profiling graphs from OSWorld S3 runs."
    )
    parser.add_argument(
        "--run",
        nargs="+",
        required=False,
        help=(
            "Run input(s): either a directory containing rollout_* subdirs, or a "
            "run prefix used with suffixed rollout dirs (e.g. .../results_xxx)."
        ),
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Optional explicit output directory. If set with multiple --run values, each run gets a subdir.",
    )
    args = parser.parse_args()

    run_inputs = list(args.run or [])
    if not run_inputs:
        inferred = autodiscover_latest_run_input(REPO_ROOT)
        if inferred is None:
            raise RuntimeError(
                "No memory profiling artifacts found for auto-discovery. "
                "Pass --run explicitly."
            )
        run_inputs = [inferred]
        print(f"auto_selected_run={inferred}")

    for run_input in run_inputs:
        if args.output_dir and len(run_inputs) > 1:
            subdir = os.path.join(args.output_dir, os.path.basename(run_input.rstrip("/")))
            run_for_input(run_input, subdir)
        else:
            run_for_input(run_input, args.output_dir)


if __name__ == "__main__":
    main()
