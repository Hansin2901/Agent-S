#!/usr/bin/env python3
"""Test the new logging/persistence wiring without spawning real VMs or
calling any LLM. Validates:

  1. RunRecorder writes one round_NN/ directory per call with a manifest
     listing winner + losers, and a branch_<i>_<verdict>/ subdir per
     trajectory containing screenshots, plans, actions, traj.jsonl.
  2. HostMemorySampler captures /proc/meminfo samples in a background
     thread and produces a run_memory_summary.json compatible with the
     existing schema (fields that plot_memory_timeline.py reads).

Run with:
    python3 gui_agents/s3_parallel/scripts/test_persistence.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time

# Make the imports work without going through agents/__init__.py side effects.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)

from gui_agents.s3_parallel.core.run_recorder import RunRecorder  # noqa: E402
from gui_agents.s3_parallel.core.trajectory import (  # noqa: E402
    Trajectory,
    TrajectoryStep,
)
from osworld_setup.s3.profiling import HostMemorySampler  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_traj(branch_id: int, n_steps: int) -> Trajectory:
    return Trajectory(
        branch_id=branch_id,
        initial_screenshot=b"\x89PNG\r\n\x1a\n_initial",
        steps=[
            TrajectoryStep(
                turn_count=i + 1,
                screenshot=f"screenshot_b{branch_id}_t{i+1}".encode(),
                action_code=f"agent.click('foo_b{branch_id}_t{i+1}')",
                plan=f"PLAN body for branch {branch_id} turn {i+1}\nLine 2",
                reflection=(f"REFL for b{branch_id} t{i+1}" if i % 2 == 0 else None),
            )
            for i in range(n_steps)
        ],
        final_screenshot=b"\x89PNG_final",
        is_done=False,
        is_failed=False,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def assert_eq(actual, expected, msg=""):
    if actual != expected:
        raise AssertionError(f"{msg}: expected {expected!r} got {actual!r}")


def test_recorder_disabled_when_no_dir():
    print("test_recorder_disabled_when_no_dir...")
    rec = RunRecorder(None)
    assert rec.enabled is False
    rec.record_round_trajectories(1, [make_traj(0, 2), make_traj(1, 2)], 0)
    rec.finalize()
    print("  PASS")


def test_recorder_writes_round_dir(tmpdir):
    print("test_recorder_writes_round_dir...")
    rec = RunRecorder(tmpdir)
    assert rec.enabled is True

    trajectories = [make_traj(0, 2), make_traj(1, 2)]
    rec.record_round_trajectories(
        round_index=1,
        trajectories=trajectories,
        winner_idx=1,
        round_handles=["src-1", "clone-1"],
    )

    round_dir = os.path.join(tmpdir, "rounds", "round_01")
    assert os.path.isdir(round_dir), f"round dir not created: {round_dir}"

    manifest_path = os.path.join(round_dir, "manifest.json")
    assert os.path.isfile(manifest_path)
    manifest = json.loads(open(manifest_path).read())
    assert_eq(manifest["round_index"], 1, "manifest round_index")
    assert_eq(manifest["winner_idx"], 1, "manifest winner_idx")
    assert_eq(len(manifest["branches"]), 2, "manifest branch count")
    assert_eq(manifest["branches"][0]["verdict"], "loser")
    assert_eq(manifest["branches"][1]["verdict"], "winner")
    assert_eq(manifest["branches"][0]["vm_id"], "src-1")
    assert_eq(manifest["branches"][1]["vm_id"], "clone-1")

    loser_dir = os.path.join(round_dir, "branch_0_loser")
    winner_dir = os.path.join(round_dir, "branch_1_winner")
    assert os.path.isdir(loser_dir), loser_dir
    assert os.path.isdir(winner_dir), winner_dir

    # Loser branch should have all expected artifacts.
    assert os.path.isfile(os.path.join(loser_dir, "screenshot_initial.png"))
    assert os.path.isfile(os.path.join(loser_dir, "screenshot_final.png"))
    assert os.path.isfile(os.path.join(loser_dir, "step_1_screenshot.png"))
    assert os.path.isfile(os.path.join(loser_dir, "step_2_screenshot.png"))
    assert os.path.isfile(os.path.join(loser_dir, "step_1_plan.txt"))
    assert os.path.isfile(os.path.join(loser_dir, "step_1_action.txt"))
    assert os.path.isfile(os.path.join(loser_dir, "step_1_reflection.txt"))
    # Step 2 had reflection=None, so its reflection file should NOT exist.
    assert not os.path.isfile(os.path.join(loser_dir, "step_2_reflection.txt"))

    # traj.jsonl must have one row per step.
    with open(os.path.join(loser_dir, "traj.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert_eq(len(rows), 2, "traj.jsonl row count")
    assert_eq(rows[0]["turn"], 1)
    assert_eq(rows[1]["turn"], 2)
    assert "agent.click" in rows[0]["action"]
    print("  PASS")


def test_recorder_handles_three_branches(tmpdir):
    print("test_recorder_handles_three_branches...")
    rec = RunRecorder(tmpdir)
    trajectories = [make_traj(i, 1) for i in range(3)]
    rec.record_round_trajectories(round_index=2, trajectories=trajectories,
                                  winner_idx=2)
    round_dir = os.path.join(tmpdir, "rounds", "round_02")
    assert os.path.isdir(os.path.join(round_dir, "branch_0_loser"))
    assert os.path.isdir(os.path.join(round_dir, "branch_1_loser"))
    assert os.path.isdir(os.path.join(round_dir, "branch_2_winner"))
    print("  PASS")


def test_recorder_unknown_when_winner_idx_none(tmpdir):
    print("test_recorder_unknown_when_winner_idx_none...")
    rec = RunRecorder(tmpdir)
    rec.record_round_trajectories(round_index=3,
                                  trajectories=[make_traj(0, 1), make_traj(1, 1)],
                                  winner_idx=None)
    round_dir = os.path.join(tmpdir, "rounds", "round_03")
    assert os.path.isdir(os.path.join(round_dir, "branch_0_unknown"))
    assert os.path.isdir(os.path.join(round_dir, "branch_1_unknown"))
    print("  PASS")


def test_recorder_selector_thoughts(tmpdir):
    print("test_recorder_selector_thoughts...")
    rec = RunRecorder(tmpdir)
    rec.record_round_trajectories(round_index=4,
                                  trajectories=[make_traj(0, 1), make_traj(1, 1)],
                                  winner_idx=0)
    rec.record_selector_verdict(round_index=4, winner_idx=0,
                                thoughts="Branch 0 made progress, branch 1 stalled.")
    path = os.path.join(tmpdir, "rounds", "round_04", "selector_thoughts.txt")
    assert os.path.isfile(path)
    body = open(path).read()
    assert "Branch 0 made progress" in body
    assert "winner_idx: 0" in body
    print("  PASS")


def test_memory_sampler_captures_proc_meminfo(tmpdir):
    print("test_memory_sampler_captures_proc_meminfo...")
    sampler = HostMemorySampler(
        sample_interval_sec=0.2,
        include_libvirt_domains=False,  # don't shell out to virsh in unit test
    )
    sampler.start()
    sampler.start_task("os", "fake-task-id", tmpdir)
    time.sleep(0.7)  # ~3 samples
    sampler.finish_task(status="success")
    sampler.stop()

    per_task, summary = sampler.build_outputs(
        total_planned_tasks=1, successful_tasks=1, failed_tasks=0,
    )

    # Schema sanity: existing plotters key off these.
    assert summary["profiling_enabled"] is True
    assert "host_total_memory_mb" in summary
    assert summary["sampling"]["total_samples"] >= 2, (
        f"expected >=2 samples, got {summary['sampling']['total_samples']}"
    )
    assert summary["task_counts"]["successful"] == 1
    assert "memory_aggregates" in summary
    assert "rss_mb" in summary["memory_aggregates"]
    assert summary["memory_aggregates"]["rss_mb"]["count"] >= 2

    assert len(per_task) == 1
    pt = per_task[0]
    assert pt["domain"] == "os"
    assert pt["example_id"] == "fake-task-id"
    assert pt["sample_count"] >= 2
    assert pt["status"] == "success"
    print(f"  PASS — captured {summary['sampling']['total_samples']} samples in 0.7s, "
          f"used_mb avg {summary['memory_aggregates']['rss_mb']['avg']:.0f}")


def test_memory_sampler_writes_summary_json(tmpdir):
    """Mimic what run_parallel_kvm._write_memory_outputs would do, end to end."""
    print("test_memory_sampler_writes_summary_json...")
    sampler = HostMemorySampler(
        sample_interval_sec=0.2,
        include_libvirt_domains=False,
    )
    sampler.start()
    sampler.start_task("os", "fake-task-id", tmpdir)
    time.sleep(0.5)
    sampler.finish_task(status="success")
    sampler.stop()

    per_task, summary = sampler.build_outputs(1, 1, 0)
    summary_path = os.path.join(tmpdir, "run_memory_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Re-read and validate fields the existing plot_memory_timeline.py uses.
    loaded = json.loads(open(summary_path).read())
    for required in ("profiling_enabled", "sample_interval_sec",
                     "host_total_memory_mb", "timestamps",
                     "task_counts", "sampling", "memory_aggregates"):
        assert required in loaded, f"missing field {required}"
    print("  PASS")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    tests = [
        test_recorder_disabled_when_no_dir,
        test_recorder_writes_round_dir,
        test_recorder_handles_three_branches,
        test_recorder_unknown_when_winner_idx_none,
        test_recorder_selector_thoughts,
        test_memory_sampler_captures_proc_meminfo,
        test_memory_sampler_writes_summary_json,
    ]
    failed = 0
    for t in tests:
        try:
            sig_count = t.__code__.co_argcount
            if sig_count == 0:
                t()
            else:
                tmp = tempfile.mkdtemp(prefix="kvm_persist_test_")
                try:
                    t(tmp)
                finally:
                    import shutil
                    shutil.rmtree(tmp, ignore_errors=True)
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}")
            failed += 1
    print()
    if failed:
        print(f"{failed}/{len(tests)} failed")
        return 1
    print(f"all {len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
