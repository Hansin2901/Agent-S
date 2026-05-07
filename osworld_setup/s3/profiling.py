"""Host memory + latency profiling helpers shared between runners.

Extracted from `run_local.py` so `run_parallel_kvm.py` (and any future
runner) can produce the same JSON schema that `plot_memory_timeline.py`,
`plot_task_latency.py`, `generate_canonical_report.py` and friends already
consume — without re-implementing the sampler.

`run_local.py` keeps its in-script copy untouched for backwards
compatibility; nothing here mutates that file.
"""
from __future__ import annotations

import datetime
import logging
import os
import threading
import time
from typing import List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers — copied verbatim from osworld_setup/s3/run_local.py
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def summarize_numeric_values(values: List[float]) -> dict:
    return {
        "count": len(values),
        "avg": (sum(values) / len(values)) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def read_meminfo_mb() -> dict:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return {}

    kb: dict = {}
    for line in lines:
        key, _, rest = line.partition(":")
        value, _, _ = rest.strip().partition(" ")
        try:
            kb[key.strip()] = int(value)
        except ValueError:
            continue

    def to_mb(name):
        v = kb.get(name)
        return (v / 1024.0) if v is not None else None

    total = kb.get("MemTotal")
    avail = kb.get("MemAvailable")
    used_mb = ((total - avail) / 1024.0) if total is not None and avail is not None else None

    swap_total = kb.get("SwapTotal")
    swap_free = kb.get("SwapFree")
    swap_used_mb = (
        ((swap_total - swap_free) / 1024.0)
        if swap_total is not None and swap_free is not None
        else None
    )

    return {
        "total_mb": to_mb("MemTotal"),
        "used_mb": used_mb,
        "available_mb": to_mb("MemAvailable"),
        "free_mb": to_mb("MemFree"),
        "buffers_mb": to_mb("Buffers"),
        "cached_mb": to_mb("Cached"),
        "swap_total_mb": to_mb("SwapTotal"),
        "swap_used_mb": swap_used_mb,
    }


# ---------------------------------------------------------------------------
# HostMemorySampler — schema-compatible with run_local.py's version.
# Differences:
#   - Docker container monitoring is optional and disabled by default
#     (KVM runs don't have docker containers to monitor).
#   - Adds optional libvirt domain monitoring via `virsh dominfo` for
#     per-VM RSS approximation when KVM domains are running.
# ---------------------------------------------------------------------------


class HostMemorySampler:
    """Background thread that samples /proc/meminfo every N seconds and
    optionally probes libvirt domains for per-VM memory.

    Output schema matches run_local.py's HostMemorySampler so existing
    plotters work on the produced JSON.
    """

    def __init__(
        self,
        sample_interval_sec: float,
        include_libvirt_domains: bool = True,
        libvirt_uri: str = "qemu:///system",
    ):
        self.sample_interval_sec = sample_interval_sec if sample_interval_sec > 0 else 5.0
        self.include_libvirt_domains = include_libvirt_domains
        self.libvirt_uri = libvirt_uri

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._meminfo_failures = 0
        self._sampling_errors = 0

        self._samples: List[dict] = []
        self._task_windows: List[dict] = []
        self._active_task: Optional[dict] = None

        self._profiling_start_iso: Optional[str] = None
        self._profiling_end_iso: Optional[str] = None

        self._host_total_mb: Optional[float] = None

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._profiling_start_iso = utc_now_iso()
        initial = read_meminfo_mb()
        self._host_total_mb = initial.get("total_mb") if initial else None
        self._thread = threading.Thread(
            target=self._sample_loop,
            name="host-memory-sampler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            self._profiling_end_iso = utc_now_iso()
            return
        self._stop_event.set()
        self._thread.join(timeout=max(1.0, self.sample_interval_sec * 2.0))
        self._profiling_end_iso = utc_now_iso()

    def start_task(self, domain: str, example_id: str, example_result_dir: str) -> None:
        with self._lock:
            self._active_task = {
                "domain": domain,
                "example_id": example_id,
                "example_result_dir": example_result_dir,
                "task_start_iso": utc_now_iso(),
                "task_start_unix_sec": time.time(),
            }

    def finish_task(self, status: str, error: Optional[str] = None) -> None:
        with self._lock:
            if self._active_task is None:
                return
            completed = dict(self._active_task)
            completed.update({
                "task_end_iso": utc_now_iso(),
                "task_end_unix_sec": time.time(),
                "status": status,
                "error": error,
            })
            self._task_windows.append(completed)
            self._active_task = None

    # -- sampling -----------------------------------------------------------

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
        timestamp_iso = utc_now_iso()

        with self._lock:
            active_task = dict(self._active_task) if self._active_task is not None else None

        system_mem = read_meminfo_mb()
        if not system_mem or system_mem.get("used_mb") is None:
            with self._lock:
                self._meminfo_failures += 1

        if self._host_total_mb is None and system_mem.get("total_mb") is not None:
            self._host_total_mb = system_mem.get("total_mb")

        domains = self._read_libvirt_domains() if self.include_libvirt_domains else []

        # Schema preserved from run_local.py: rss_mb = system used MB (back-compat
        # for the existing plotters that key off this field).
        sample = {
            "timestamp_iso": timestamp_iso,
            "timestamp_unix_sec": timestamp_unix_sec,
            "lookup_ok": system_mem.get("used_mb") is not None,
            "rss_mb": system_mem.get("used_mb"),
            "vms_mb": None,
            "process_count": len(domains),
            "system": system_mem,
            "containers": domains,  # named "containers" for back-compat with old schema
            "task": None,
        }
        if active_task is not None:
            sample["task"] = {
                "domain": active_task.get("domain"),
                "example_id": active_task.get("example_id"),
                "example_result_dir": active_task.get("example_result_dir"),
            }
        with self._lock:
            self._samples.append(sample)

    def _read_libvirt_domains(self) -> List[dict]:
        """Probe each running libvirt domain for currentMemory via `virsh dommemstat`.
        Best-effort — returns an empty list if virsh isn't available or fails."""
        import subprocess

        try:
            r = subprocess.run(
                ["virsh", "-c", self.libvirt_uri, "list", "--name", "--state-running"],
                text=True, capture_output=True, timeout=5.0,
            )
            if r.returncode != 0:
                return []
            names = [n for n in (r.stdout or "").splitlines() if n.strip()]
        except (OSError, subprocess.SubprocessError):
            return []

        out = []
        for name in names:
            mem_mb = None
            try:
                rs = subprocess.run(
                    ["virsh", "-c", self.libvirt_uri, "dommemstat", name],
                    text=True, capture_output=True, timeout=5.0,
                )
                # `virsh dommemstat` reports rss <kb> if the agent is running.
                for line in (rs.stdout or "").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 2 and parts[0].lower() == "rss":
                        try:
                            mem_mb = int(parts[1]) / 1024.0
                        except ValueError:
                            pass
                        break
                # Fallback: dominfo's "Used memory".
                if mem_mb is None:
                    rs = subprocess.run(
                        ["virsh", "-c", self.libvirt_uri, "dominfo", name],
                        text=True, capture_output=True, timeout=5.0,
                    )
                    for line in (rs.stdout or "").splitlines():
                        if line.startswith("Used memory:"):
                            try:
                                # "Used memory: 4194304 KiB"
                                mem_mb = int(line.split(":")[1].strip().split()[0]) / 1024.0
                            except (ValueError, IndexError):
                                pass
                            break
            except (OSError, subprocess.SubprocessError):
                pass
            out.append({
                "id": name,
                "name": name,
                "image": "kvm",   # mirrors the docker schema
                "memory_mb": mem_mb,
            })
        return out

    # -- output -------------------------------------------------------------

    @staticmethod
    def _aggregate_containers(samples: List[dict]) -> dict:
        per_name: dict = {}
        for sample in samples:
            for c in sample.get("containers") or []:
                name = c.get("name")
                mem = c.get("memory_mb")
                if not name:
                    continue
                entry = per_name.setdefault(
                    name,
                    {"image": c.get("image"), "values": [], "id_last_seen": c.get("id")},
                )
                entry["id_last_seen"] = c.get("id") or entry.get("id_last_seen")
                if not entry.get("image") and c.get("image"):
                    entry["image"] = c.get("image")
                if mem is not None:
                    entry["values"].append(mem)
        out: dict = {}
        for name, entry in per_name.items():
            values = entry["values"]
            out[name] = {
                "image": entry.get("image"),
                "id_last_seen": entry.get("id_last_seen"),
                "sample_count": len(values),
                "peak_mb": max(values) if values else None,
                "avg_mb": (sum(values) / len(values)) if values else None,
                "min_mb": min(values) if values else None,
            }
        return out

    def build_outputs(
        self,
        total_planned_tasks: int,
        successful_tasks: int,
        failed_tasks: int,
    ):
        with self._lock:
            samples = [dict(x) for x in self._samples]
            task_windows = [dict(x) for x in self._task_windows]
            active_task = dict(self._active_task) if self._active_task is not None else None
            meminfo_failures = self._meminfo_failures
            sampling_errors = self._sampling_errors

        if active_task is not None:
            active_task.update({
                "task_end_iso": utc_now_iso(),
                "task_end_unix_sec": time.time(),
                "status": "interrupted",
                "error": "Task context still active when profiling stopped.",
            })
            task_windows.append(active_task)

        per_task_payloads = []
        for task in task_windows:
            start_ts = task.get("task_start_unix_sec")
            end_ts = task.get("task_end_unix_sec")
            task_samples = [
                sample for sample in samples
                if sample.get("timestamp_unix_sec") is not None
                and start_ts is not None and end_ts is not None
                and start_ts <= sample["timestamp_unix_sec"] <= end_ts
            ]
            rss_values = [x["rss_mb"] for x in task_samples if x.get("rss_mb") is not None]
            available_values = [
                (x.get("system") or {}).get("available_mb")
                for x in task_samples
                if (x.get("system") or {}).get("available_mb") is not None
            ]
            containers_summary = self._aggregate_containers(task_samples)
            per_task_payloads.append({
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
                "host_total_memory_mb": self._host_total_mb,
                "memory_summary": {
                    "rss_mb": summarize_numeric_values(rss_values),
                    "vms_mb": summarize_numeric_values([]),
                    "peak_rss_mb": max(rss_values) if rss_values else None,
                    "system_available_min_mb": min(available_values) if available_values else None,
                },
                "containers_summary": containers_summary,
                "samples": task_samples,
                "example_result_dir": task.get("example_result_dir"),
            })

        all_rss_values = [x["rss_mb"] for x in samples if x.get("rss_mb") is not None]
        all_available_values = [
            (x.get("system") or {}).get("available_mb")
            for x in samples
            if (x.get("system") or {}).get("available_mb") is not None
        ]
        run_containers = self._aggregate_containers(samples)

        summary = {
            "profiling_enabled": True,
            "sample_interval_sec": self.sample_interval_sec,
            "host_total_memory_mb": self._host_total_mb,
            "timestamps": {
                "profiling_start_iso": self._profiling_start_iso,
                "profiling_end_iso": self._profiling_end_iso,
            },
            "task_counts": {
                "planned": total_planned_tasks,
                "successful": successful_tasks,
                "failed": failed_tasks,
                "observed": len(task_windows),
            },
            "sampling": {
                "total_samples": len(samples),
                "meminfo_failures": meminfo_failures,
                "sampling_errors": sampling_errors,
            },
            "memory_aggregates": {
                "rss_mb": summarize_numeric_values(all_rss_values),
                "vms_mb": summarize_numeric_values([]),
                "peak_rss_mb": max(all_rss_values) if all_rss_values else None,
                "system_available_min_mb": (
                    min(all_available_values) if all_available_values else None
                ),
            },
            "containers_summary": run_containers,
        }
        return per_task_payloads, summary
