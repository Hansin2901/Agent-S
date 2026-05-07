#!/usr/bin/env python3
"""Per-run timing + memory analysis from a ParallelOrchestrator run.log.

Extracts every timestamped event from the log, classifies it, and produces
4 plots saved as a single PNG dashboard:

  1. Gantt chart of phases per round
     (clone | rollout/LLM | selector+cleanup).
  2. Event timeline (scatter), x = time, y = event type, colour = category.
  3. Estimated VM memory footprint over wall clock, derived from
     domain-alive intervals × assumed per-VM RAM.
  4. LLM call latency proxy (gaps between consecutive httpx 200 OK lines)
     plus stacked bar of total time spent per phase.

Memory caveat: we never sampled /proc/meminfo during the run, so the
"memory" panel shows the *minimum* RAM the VMs were holding (number of
live domains × per-VM RAM allocation). Host overhead, qemu page cache,
and the orchestrator process aren't counted.

Usage:
    OSWORLD_VENV_PYTHON=/home/hansin/projects/CUA/OSWorld/.venv/bin/python
    $OSWORLD_VENV_PYTHON gui_agents/s3_parallel/scripts/analyze_run.py \\
        <run.log path or result_dir>
"""
from __future__ import annotations

import datetime as dt
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

# Per-VM memory allocation. Ubuntu0 / its clones inherit this from libvirt.
# Override via env if your domain XML differs.
PER_VM_GB = float(os.environ.get("PER_VM_GB", "4.0"))


# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------

TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+)")
CLONE_RE = re.compile(r"live-cloned (\S+) -> (\S+) reachable at")
SHUTDOWN_RE = re.compile(r"shut down VM (\S+)")
RELEASE_RE = re.compile(r"releasing adopted VM (\S+)")
ADOPT_RE = re.compile(r"adopted existing VM (\S+)")
HTTPX_RE = re.compile(r"httpx: HTTP Request: POST.*200 OK")
PLAN_RE = re.compile(r"desktopenv\.agent: PLAN:")
REFL_RE = re.compile(r"desktopenv\.agent: REFLECTION:")
SCREEN_RE = re.compile(r"pycontroller: Got screenshot successfully")
CMD_RE = re.compile(r"pycontroller: Command executed successfully")
GROUND_RE = re.compile(r"RAW GROUNDING MODEL RESPONSE")


@dataclass
class Event:
    t: dt.datetime
    kind: str            # category
    payload: str = ""    # extra, e.g. vm_id


def parse_ts(line: str) -> Optional[dt.datetime]:
    m = TS_RE.match(line)
    if not m:
        return None
    return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f")


def classify(line: str) -> Optional[Tuple[str, str]]:
    m = CLONE_RE.search(line)
    if m:
        return ("clone_done", f"{m.group(1)}->{m.group(2)}")
    m = SHUTDOWN_RE.search(line)
    if m:
        return ("shutdown", m.group(1))
    m = RELEASE_RE.search(line)
    if m:
        return ("release", m.group(1))
    m = ADOPT_RE.search(line)
    if m:
        return ("adopt", m.group(1))
    if HTTPX_RE.search(line):
        return ("llm_call", "")
    if PLAN_RE.search(line):
        return ("plan", "")
    if REFL_RE.search(line):
        return ("reflect", "")
    if SCREEN_RE.search(line):
        return ("screenshot", "")
    if CMD_RE.search(line):
        return ("controller_cmd", "")
    if GROUND_RE.search(line):
        return ("grounding", "")
    return None


def parse_log(log_path: str) -> List[Event]:
    """Some lines (eg `RAW GROUNDING MODEL RESPONSE: ...`, `Response success!`)
    are emitted via `print()` rather than the logger, so they have no
    timestamp prefix. We attach those to the last-seen logger timestamp."""
    events: List[Event] = []
    last_ts: Optional[dt.datetime] = None
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            ts = parse_ts(line)
            if ts is not None:
                last_ts = ts
            effective_ts = ts if ts is not None else last_ts
            if effective_ts is None:
                continue
            cls = classify(line)
            if cls is None:
                continue
            kind, payload = cls
            events.append(Event(effective_ts, kind, payload))
    return events


# ---------------------------------------------------------------------------
# Round inference
# ---------------------------------------------------------------------------

@dataclass
class Round:
    index: int
    clone_start: Optional[dt.datetime]   # rough — last shutdown before this round
    clone_done: dt.datetime              # live-cloned event
    round_end: dt.datetime               # loser shutdown OR next clone_start
    new_clone_id: str
    source_id: str

    @property
    def clone_duration(self) -> float:
        if self.clone_start is None:
            return 0.0
        return (self.clone_done - self.clone_start).total_seconds()

    @property
    def rollout_duration(self) -> float:
        return (self.round_end - self.clone_done).total_seconds()

    @property
    def total_duration(self) -> float:
        return self.clone_duration + self.rollout_duration


def derive_rounds(events: List[Event]) -> List[Round]:
    clones = [e for e in events if e.kind == "clone_done"]
    shutdowns = [e for e in events if e.kind in ("shutdown", "release")]
    adopts = [e for e in events if e.kind == "adopt"]

    rounds: List[Round] = []
    for i, ce in enumerate(clones):
        # Clone-start: previous shutdown OR adopt event (round 1 case).
        prev_shutdowns = [s for s in shutdowns if s.t < ce.t]
        prev_adopts = [a for a in adopts if a.t < ce.t]
        candidates = prev_shutdowns + prev_adopts
        clone_start = max(candidates, key=lambda e: e.t).t if candidates else None

        # Round end: next loser shutdown (the one that happens before the
        # next clone_done). For final round, use last shutdown in the log.
        next_clone = clones[i + 1].t if i + 1 < len(clones) else None
        round_shutdowns = [s for s in shutdowns
                           if s.t > ce.t and (next_clone is None or s.t < next_clone)]
        if round_shutdowns:
            round_end = round_shutdowns[0].t
        elif next_clone is not None:
            round_end = next_clone
        else:
            round_end = events[-1].t

        src, new = ce.payload.split("->")
        rounds.append(Round(
            index=i + 1,
            clone_start=clone_start,
            clone_done=ce.t,
            round_end=round_end,
            new_clone_id=new,
            source_id=src,
        ))
    return rounds


# ---------------------------------------------------------------------------
# Live-VM count over time → memory estimate
# ---------------------------------------------------------------------------

def vm_count_series(events: List[Event]) -> Tuple[List[dt.datetime], List[int]]:
    """Step function of #live VMs (clones only) over time.

    Walks the event list and increments on clone_done, decrements on
    shutdown. Adopt/release reflect Ubuntu0's lifecycle (always 1 source
    alive across the run); we add 1 baseline for the source.
    """
    times = []
    counts = []
    current = 0
    for e in events:
        if e.kind == "clone_done":
            current += 1
        elif e.kind == "shutdown":
            current -= 1
        else:
            continue
        times.append(e.t)
        counts.append(current)
    return times, counts


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

PHASE_COLORS = {
    "clone": "#5b9bd5",        # blue
    "rollout": "#70ad47",      # green
}

EVENT_COLORS = {
    "clone_done": "#1f77b4",
    "shutdown": "#d62728",
    "release": "#9467bd",
    "adopt": "#9467bd",
    "llm_call": "#2ca02c",
    "plan": "#ff7f0e",
    "reflect": "#ffbb78",
    "screenshot": "#bcbd22",
    "controller_cmd": "#17becf",
    "grounding": "#e377c2",
}

EVENT_ORDER = [
    "screenshot", "controller_cmd", "grounding", "plan", "reflect",
    "llm_call", "clone_done", "shutdown", "release", "adopt",
]


def render_dashboard(events: List[Event], rounds: List[Round],
                     out_path: str) -> Dict:
    if not events or not rounds:
        raise RuntimeError("no events parsed; nothing to plot")

    t0 = events[0].t

    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.6, 1.2, 1.0, 1.0],
                          hspace=0.55, wspace=0.18)

    # --- 1. Gantt: clone vs rollout per round -----------------------------
    ax1 = fig.add_subplot(gs[0, :])
    for r in rounds:
        if r.clone_start is not None:
            ax1.barh(r.index,
                     r.clone_duration,
                     left=(r.clone_start - t0).total_seconds(),
                     color=PHASE_COLORS["clone"],
                     edgecolor="#333", linewidth=0.5)
        ax1.barh(r.index,
                 r.rollout_duration,
                 left=(r.clone_done - t0).total_seconds(),
                 color=PHASE_COLORS["rollout"],
                 edgecolor="#333", linewidth=0.5)
        # Label clone duration on the bar
        if r.clone_duration > 5:
            ax1.text((r.clone_start - t0).total_seconds() + r.clone_duration / 2,
                     r.index, f"{r.clone_duration:.0f}s",
                     ha="center", va="center", fontsize=8, color="white")
        if r.rollout_duration > 5:
            ax1.text((r.clone_done - t0).total_seconds() + r.rollout_duration / 2,
                     r.index, f"{r.rollout_duration:.0f}s",
                     ha="center", va="center", fontsize=8, color="white")
    ax1.set_yticks([r.index for r in rounds])
    ax1.set_yticklabels([f"R{r.index}" for r in rounds])
    ax1.set_xlabel("Wall clock from run start (seconds)")
    ax1.set_title("Per-round phase timeline (Gantt)")
    ax1.invert_yaxis()
    ax1.grid(axis="x", linestyle=":", alpha=0.4)
    ax1.legend(handles=[
        mpatches.Patch(color=PHASE_COLORS["clone"], label="cloning (snapshot + restore + proxy)"),
        mpatches.Patch(color=PHASE_COLORS["rollout"], label="rollout (LLM + actions + selector)"),
    ], loc="upper right", fontsize=9)

    # --- 2. Event scatter -------------------------------------------------
    ax2 = fig.add_subplot(gs[1, :])
    y_idx = {kind: i for i, kind in enumerate(EVENT_ORDER)}
    for e in events:
        if e.kind not in y_idx:
            continue
        ax2.scatter((e.t - t0).total_seconds(), y_idx[e.kind],
                    c=EVENT_COLORS.get(e.kind, "#888"),
                    s=18, alpha=0.7, edgecolors="none")
    ax2.set_yticks(list(y_idx.values()))
    ax2.set_yticklabels(list(y_idx.keys()))
    ax2.set_xlabel("Wall clock from run start (seconds)")
    ax2.set_title("Event timeline — every parsed log event by type")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    ax2.invert_yaxis()

    # --- 3. Estimated VM RAM over time ------------------------------------
    ax3 = fig.add_subplot(gs[2, 0])
    times, counts = vm_count_series(events)
    if times:
        # Add 1 for the always-alive adopted Ubuntu0.
        x = [(t - t0).total_seconds() for t in times]
        clones_only = counts
        with_source = [c + 1 for c in counts]
        ax3.step(x, [c * PER_VM_GB for c in with_source], where="post",
                 color="#cf5500", label=f"VMs alive × {PER_VM_GB:g} GB")
        ax3.fill_between(x, 0, [c * PER_VM_GB for c in with_source],
                         step="post", color="#cf5500", alpha=0.18)
        ax3.set_ylim(bottom=0)
    ax3.set_xlabel("Wall clock (s)")
    ax3.set_ylabel("Estimated RAM (GB)")
    ax3.set_title("Estimated VM memory footprint")
    ax3.grid(linestyle=":", alpha=0.4)
    ax3.legend(loc="lower right", fontsize=9)

    # --- 4. Total time per phase + per-round bar --------------------------
    ax4 = fig.add_subplot(gs[2, 1])
    total_clone = sum(r.clone_duration for r in rounds)
    total_rollout = sum(r.rollout_duration for r in rounds)
    total_run = (events[-1].t - t0).total_seconds()
    other = max(0.0, total_run - total_clone - total_rollout)
    ax4.bar(["clone", "rollout/LLM", "other"],
            [total_clone, total_rollout, other],
            color=[PHASE_COLORS["clone"], PHASE_COLORS["rollout"], "#aaa"])
    for i, v in enumerate([total_clone, total_rollout, other]):
        ax4.text(i, v + 5, f"{v:.0f}s\n({100*v/total_run:.0f}%)",
                 ha="center", fontsize=9)
    ax4.set_ylabel("seconds")
    ax4.set_title(f"Total time by phase  (run = {total_run:.0f}s)")
    ax4.grid(axis="y", linestyle=":", alpha=0.4)

    # --- 5. Per-round duration breakdown bar ------------------------------
    ax5 = fig.add_subplot(gs[3, :])
    indices = [r.index for r in rounds]
    clone_durs = [r.clone_duration for r in rounds]
    rollout_durs = [r.rollout_duration for r in rounds]
    ax5.bar(indices, clone_durs, label="clone",
            color=PHASE_COLORS["clone"])
    ax5.bar(indices, rollout_durs, bottom=clone_durs, label="rollout/LLM",
            color=PHASE_COLORS["rollout"])
    for i, r in enumerate(rounds):
        total = r.clone_duration + r.rollout_duration
        ax5.text(r.index, total + 1, f"{total:.0f}s",
                 ha="center", fontsize=8, color="#333")
    ax5.set_xticks(indices)
    ax5.set_xticklabels([f"R{i}" for i in indices])
    ax5.set_xlabel("Round")
    ax5.set_ylabel("seconds")
    ax5.set_title("Per-round duration: clone vs rollout")
    ax5.legend(loc="upper right", fontsize=9)
    ax5.grid(axis="y", linestyle=":", alpha=0.4)

    fig.suptitle(f"ParallelOrchestrator run analysis  ({len(rounds)} rounds, "
                 f"{total_run:.0f}s total)", fontsize=14, y=0.995)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Stats summary returned for stdout printing.
    return {
        "n_rounds": len(rounds),
        "total_run_s": total_run,
        "total_clone_s": total_clone,
        "total_rollout_s": total_rollout,
        "total_other_s": other,
        "avg_clone_s": total_clone / len(rounds),
        "avg_rollout_s": total_rollout / len(rounds),
        "n_llm_calls": sum(1 for e in events if e.kind == "llm_call"),
        "n_plans": sum(1 for e in events if e.kind == "plan"),
        "n_reflections": sum(1 for e in events if e.kind == "reflect"),
        "n_grounding_calls": sum(1 for e in events if e.kind == "grounding"),
        "n_screenshots": sum(1 for e in events if e.kind == "screenshot"),
        "n_actions_executed": sum(1 for e in events if e.kind == "controller_cmd"),
        "n_clones": sum(1 for e in events if e.kind == "clone_done"),
        "n_shutdowns": sum(1 for e in events if e.kind == "shutdown"),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: List[str]) -> int:
    if len(argv) != 2:
        print("usage: analyze_run.py <run.log path or result_dir>", file=sys.stderr)
        return 1
    arg = argv[1]
    if os.path.isdir(arg):
        log_path = os.path.join(arg, "run.log")
        result_dir = arg
    else:
        log_path = arg
        result_dir = os.path.dirname(arg) or "."
    if not os.path.exists(log_path):
        print(f"run.log not found: {log_path}", file=sys.stderr)
        return 2

    events = parse_log(log_path)
    rounds = derive_rounds(events)

    base = os.path.basename(os.path.normpath(result_dir))
    fallback_dir = os.path.expanduser("~")
    out_path = os.path.join(result_dir, "analysis.png")
    try:
        with open(out_path, "wb"):
            pass
    except (OSError, PermissionError):
        out_path = os.path.join(fallback_dir, f"{base}.analysis.png")

    stats = render_dashboard(events, rounds, out_path)

    print(f"wrote {out_path}")
    print()
    print("== summary ==")
    print(f"  rounds:               {stats['n_rounds']}")
    print(f"  total wall clock:     {stats['total_run_s']:.0f} s "
          f"({stats['total_run_s']/60:.1f} min)")
    print(f"  time spent cloning:   {stats['total_clone_s']:.0f} s "
          f"({100 * stats['total_clone_s']/stats['total_run_s']:.0f}%, "
          f"avg {stats['avg_clone_s']:.1f}s/round)")
    print(f"  time in rollout/LLM:  {stats['total_rollout_s']:.0f} s "
          f"({100 * stats['total_rollout_s']/stats['total_run_s']:.0f}%, "
          f"avg {stats['avg_rollout_s']:.1f}s/round)")
    print(f"  other (overhead):     {stats['total_other_s']:.0f} s")
    print()
    print("== event counts ==")
    print(f"  LLM (httpx 200 OK):   {stats['n_llm_calls']}")
    print(f"  PLAN blocks:          {stats['n_plans']}")
    print(f"  REFLECTION blocks:    {stats['n_reflections']}")
    print(f"  grounding outputs:    {stats['n_grounding_calls']}")
    print(f"  screenshots fetched:  {stats['n_screenshots']}")
    print(f"  controller commands:  {stats['n_actions_executed']}")
    print(f"  clones created:       {stats['n_clones']}")
    print(f"  domain shutdowns:     {stats['n_shutdowns']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
