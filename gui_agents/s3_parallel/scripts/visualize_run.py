#!/usr/bin/env python3
"""Build an HTML visualization of a ParallelOrchestrator run from its run.log.

Reconstructs:
  - The per-round source / new-clone identities.
  - Which branch lost (= which one got `shut down` in the inter-round gap).
  - The grounded action each branch executed that round (best-effort, by
    chronological order of `(Grounded Action)` markers within the round).
  - The winner chain across rounds.

Output: <result_dir>/visualization.html — open in a browser. Self-contained,
no JS dependencies, just HTML + inline CSS.

Usage:
    python3 gui_agents/s3_parallel/scripts/visualize_run.py <run_log_path>
    # or:
    python3 gui_agents/s3_parallel/scripts/visualize_run.py <result_dir>
"""
from __future__ import annotations

import html
import os
import re
import sys
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Round:
    index: int                     # 1-based
    source_id: str                 # the existing winner that's being cloned
    new_clone_id: str              # the freshly-cloned sub-clone
    loser_id: Optional[str] = None # vm_id that was shut down at end of round
    winner_id: Optional[str] = None
    line_start: int = 0
    line_end: int = 0
    actions: List[str] = field(default_factory=list)
    # Branch labels for display
    branch0_id: str = ""           # the source's branch
    branch1_id: str = ""           # the new clone's branch
    branch0_action: str = ""
    branch1_action: str = ""
    selector_picked: Optional[str] = None  # "1" or "2", as the selector reported
    selector_thoughts: str = ""


CLONE_RE = re.compile(
    r"live-cloned (?P<src>\S+) -> (?P<new>\S+) reachable at"
)
SHUTDOWN_RE = re.compile(r"shut down VM (?P<vm>\S+)")
RELEASE_RE = re.compile(r"releasing adopted VM (?P<vm>\S+)")
SELECTOR_RE = re.compile(
    r"TOT_SELECTOR_THOUGHTS n=(?P<n>\d+) picked=(?P<picked>\S+) thoughts=(?P<thoughts>.*)$"
)
TIMESTAMP_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+)")
GROUNDED_ACTION_HEADER = re.compile(r"\(Grounded Action\)")
PYTHON_FENCE = re.compile(r"```python")
END_FENCE = re.compile(r"^```\s*$")


def parse_log(log_path: str) -> List[Round]:
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    # Pass 1: find all round-bounding events.
    clone_events = []   # (line_idx, src, new)
    shutdown_events = []  # (line_idx, vm_id)
    for i, line in enumerate(lines):
        m = CLONE_RE.search(line)
        if m:
            clone_events.append((i, m.group("src"), m.group("new")))
            continue
        m = SHUTDOWN_RE.search(line)
        if m:
            shutdown_events.append((i, m.group("vm"), "destroy"))
            continue
        m = RELEASE_RE.search(line)
        if m:
            shutdown_events.append((i, m.group("vm"), "release"))

    # Build rounds. Each clone event starts a round; the round ends at
    # the next clone event (or end-of-log).
    rounds: List[Round] = []
    for r_idx, (line_idx, src, new) in enumerate(clone_events, start=1):
        end_line = (
            clone_events[r_idx][0] - 1 if r_idx < len(clone_events) else len(lines) - 1
        )
        rounds.append(Round(
            index=r_idx,
            source_id=src,
            new_clone_id=new,
            line_start=line_idx,
            line_end=end_line,
        ))

    # Pass 2: figure out the loser/winner of each round by which shutdown
    # happens within its window.
    for r in rounds:
        candidates = [src_vm for ln, src_vm, _ in shutdown_events
                      if r.line_start < ln <= r.line_end]
        # In normal mid-run rounds, exactly one shutdown happens — the loser.
        # In the final round, two shutdowns happen: loser then winner
        # (outer-finally cleanup). The first one is the loser.
        if candidates:
            r.loser_id = candidates[0]
        # Winner = whichever of {source, new_clone} isn't the loser.
        if r.loser_id == r.source_id:
            r.winner_id = r.new_clone_id
        elif r.loser_id == r.new_clone_id:
            r.winner_id = r.source_id
        elif r.loser_id is None:
            # Final round may not have a clear loser; infer from next round
            # if any. Otherwise leave unknown.
            pass

    # Pass 3a: extract actions per round.
    for r in rounds:
        actions = _extract_actions(lines, r.line_start, r.line_end)
        r.actions = actions

    # Pass 3b: extract selector reasoning per round (logged by ToTAgent).
    # The TOT_SELECTOR_THOUGHTS log line falls between the round's last
    # action and the loser shutdown.
    for r in rounds:
        for i in range(r.line_start, r.line_end + 1):
            m = SELECTOR_RE.search(lines[i])
            if m:
                r.selector_picked = m.group("picked")
                # Re-expand the literal "\n" we substituted at log time.
                r.selector_thoughts = m.group("thoughts").replace(" \\n ", "\n")
                break
        # Per round there should be 2 branches × 1 action each (depth=1).
        # In practice the model can issue more (it occasionally re-plans).
        # We attribute the FIRST action chronologically to branch0 (source)
        # and the SECOND to branch1 (new clone). Subsequent ones (if any)
        # we lump into branch0 since the source's master_agent has more
        # context and tends to re-plan.
        if len(actions) >= 1:
            r.branch0_action = actions[0]
        if len(actions) >= 2:
            r.branch1_action = actions[1]

    # Set branch labels.
    for r in rounds:
        r.branch0_id = r.source_id
        r.branch1_id = r.new_clone_id

    return rounds


def _extract_actions(lines: List[str], start: int, end: int) -> List[str]:
    """Find all `agent.<call>` lines inside ```python ... ``` fences that
    follow a (Grounded Action) header within [start, end]."""
    actions: List[str] = []
    i = start
    while i <= end:
        if GROUNDED_ACTION_HEADER.search(lines[i]):
            j = i + 1
            while j <= end and not PYTHON_FENCE.search(lines[j]):
                j += 1
            j += 1  # past opening fence
            block = []
            while j <= end and not END_FENCE.match(lines[j]):
                block.append(lines[j].rstrip())
                j += 1
            code = "\n".join(block).strip()
            if code:
                actions.append(code)
            i = j + 1
            continue
        i += 1
    return actions


def short_id(vm_id: str) -> str:
    """Pretty short label for a vm_id, eg 'cr3-94f47e'."""
    if vm_id == "Ubuntu0":
        return "Ubuntu0"
    parts = vm_id.split("-")
    # Find the LAST 'crN' segment and grab its abbreviation.
    for i in range(len(parts) - 1, -1, -1):
        if re.match(r"^cr\d+$", parts[i]) and i + 1 < len(parts):
            return f"{parts[i]}-{parts[i+1]}"
    return vm_id[-12:]


def render_html(rounds: List[Round], task_summary: dict, log_path: str) -> str:
    css = """
    body { font-family: -apple-system, BlinkMacSystemFont, sans-serif;
           margin: 24px; background: #fafafa; color: #222; }
    h1 { font-size: 22px; margin-bottom: 4px; }
    h2 { font-size: 16px; margin-top: 28px; }
    .meta { color: #666; font-size: 13px; margin-bottom: 18px; }
    .instruction { background: #fffbe6; border-left: 4px solid #f5a623;
                   padding: 10px 14px; margin: 12px 0 24px; font-size: 14px; }
    .timeline { display: flex; gap: 16px; overflow-x: auto; padding: 16px 4px;
                background: white; border: 1px solid #e1e4e8; border-radius: 8px; }
    .round { flex: 0 0 auto; min-width: 300px; max-width: 360px;
             border: 1px solid #ddd; border-radius: 6px;
             background: #f8f9fa; padding: 12px; }
    .round-header { font-weight: 600; font-size: 14px; margin-bottom: 8px;
                    color: #333; border-bottom: 1px solid #ddd;
                    padding-bottom: 6px; }
    .branch { padding: 8px 10px; margin: 6px 0; border-radius: 4px;
              font-size: 12px; line-height: 1.4; border: 2px solid transparent; }
    .branch.winner { background: #e6ffed; border-color: #2ea043; }
    .branch.loser  { background: #ffeef0; border-color: #cf222e; opacity: 0.85; }
    .branch.unknown { background: #f0f0f0; border-color: #999; }
    .branch-label { font-weight: 600; font-size: 11px; color: #555;
                    margin-bottom: 4px; }
    .vm-id { font-family: ui-monospace, Menlo, Consolas, monospace;
             font-size: 11px; color: #666; }
    .verdict { font-size: 11px; font-weight: 600; }
    .winner .verdict { color: #2ea043; }
    .loser  .verdict { color: #cf222e; }
    .action { font-family: ui-monospace, Menlo, Consolas, monospace;
              font-size: 11px; background: white; padding: 6px 8px;
              border: 1px solid #e1e4e8; border-radius: 4px;
              margin-top: 6px; white-space: pre-wrap; word-break: break-all;
              max-height: 60px; overflow-y: auto; }
    .winner-arrow { text-align: center; color: #2ea043; font-size: 20px;
                    margin: 6px 0 4px; }
    .selector { background: #f0f6ff; border: 1px solid #c0d4ee;
                border-radius: 4px; padding: 8px 10px; margin-top: 8px;
                font-size: 11px; line-height: 1.45; }
    .selector .label { font-weight: 600; color: #0969da; font-size: 11px;
                       margin-bottom: 4px; }
    .selector .body { white-space: pre-wrap; max-height: 220px;
                      overflow-y: auto; color: #444; }
    .selector .empty { color: #999; font-style: italic; }
    .chain-bar { display: flex; gap: 4px; flex-wrap: wrap; margin: 14px 0;
                 align-items: center; }
    .chain-bar .node { padding: 4px 10px; border-radius: 14px;
                       font-family: ui-monospace, Menlo, Consolas, monospace;
                       font-size: 11px; background: #2ea043; color: white; }
    .chain-bar .arrow { color: #999; font-weight: bold; }
    .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
             gap: 8px; margin: 16px 0; }
    .stat { background: white; border: 1px solid #e1e4e8; padding: 10px 12px;
            border-radius: 6px; }
    .stat-label { font-size: 11px; color: #666; text-transform: uppercase; }
    .stat-value { font-size: 18px; font-weight: 600; margin-top: 3px; }
    """

    instruction = html.escape(task_summary.get("instruction", "(unknown)"))
    domain = html.escape(task_summary.get("domain", "?"))
    task_id = html.escape(task_summary.get("task_id", "?"))
    is_done = task_summary.get("is_done", "?")
    n_rounds = len(rounds)

    # Winner chain.
    chain_parts = []
    if rounds:
        chain_parts.append(rounds[0].source_id)
        for r in rounds:
            if r.winner_id and r.winner_id != chain_parts[-1]:
                chain_parts.append(r.winner_id)

    chain_html = '<div class="chain-bar">'
    for i, vm in enumerate(chain_parts):
        chain_html += f'<span class="node">{html.escape(short_id(vm))}</span>'
        if i < len(chain_parts) - 1:
            chain_html += '<span class="arrow">→</span>'
    chain_html += "</div>"

    # Per-round columns.
    rounds_html = []
    for r in rounds:
        b0_class = "winner" if r.winner_id == r.branch0_id else (
            "loser" if r.loser_id == r.branch0_id else "unknown")
        b1_class = "winner" if r.winner_id == r.branch1_id else (
            "loser" if r.loser_id == r.branch1_id else "unknown")
        b0_verdict = "WINNER" if b0_class == "winner" else (
            "loser" if b0_class == "loser" else "?")
        b1_verdict = "WINNER" if b1_class == "winner" else (
            "loser" if b1_class == "loser" else "?")

        b0_action = html.escape(r.branch0_action) if r.branch0_action else "<em>(no action captured)</em>"
        b1_action = html.escape(r.branch1_action) if r.branch1_action else "<em>(no action captured)</em>"

        if r.selector_thoughts:
            picked = html.escape(r.selector_picked or "?")
            thoughts_html = (
                f'<div class="selector">'
                f'<div class="label">Selector picked branch {picked} — reasoning:</div>'
                f'<div class="body">{html.escape(r.selector_thoughts)}</div>'
                f'</div>'
            )
        else:
            thoughts_html = (
                '<div class="selector">'
                '<div class="label">Selector reasoning</div>'
                '<div class="body empty">(not captured — pre-dates the '
                'TOT_SELECTOR_THOUGHTS log line; future runs will include it)</div>'
                '</div>'
            )

        rounds_html.append(f"""
          <div class="round">
            <div class="round-header">Round {r.index}
              <span style="float:right; font-weight: 400; color: #888; font-size: 11px;">
                {len(r.actions)} action(s) logged
              </span>
            </div>
            <div class="branch {b0_class}">
              <div class="branch-label">Branch 0 — source <span class="verdict">{b0_verdict}</span></div>
              <div class="vm-id">{html.escape(short_id(r.branch0_id))}</div>
              <div class="action">{b0_action}</div>
            </div>
            <div class="branch {b1_class}">
              <div class="branch-label">Branch 1 — new clone <span class="verdict">{b1_verdict}</span></div>
              <div class="vm-id">{html.escape(short_id(r.branch1_id))}</div>
              <div class="action">{b1_action}</div>
            </div>
            {thoughts_html}
            <div class="winner-arrow">↓</div>
            <div style="text-align:center; font-size:11px; color:#555;">
              passes <strong>{html.escape(short_id(r.winner_id) if r.winner_id else "?")}</strong>
              to round {r.index + 1}
            </div>
          </div>
        """)

    # Stats.
    n_branch1_wins = sum(1 for r in rounds if r.winner_id == r.branch1_id)
    n_branch0_wins = sum(1 for r in rounds if r.winner_id == r.branch0_id)
    chain_depth = len(chain_parts)

    stats_html = f"""
      <div class="stats">
        <div class="stat"><div class="stat-label">Rounds</div><div class="stat-value">{n_rounds}</div></div>
        <div class="stat"><div class="stat-label">Branch-0 (source) wins</div><div class="stat-value">{n_branch0_wins}</div></div>
        <div class="stat"><div class="stat-label">Branch-1 (new clone) wins</div><div class="stat-value">{n_branch1_wins}</div></div>
        <div class="stat"><div class="stat-label">Final chain depth</div><div class="stat-value">{chain_depth}</div></div>
        <div class="stat"><div class="stat-label">Task done?</div><div class="stat-value">{is_done}</div></div>
      </div>
    """

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Run visualization</title>
<style>{css}</style></head>
<body>
  <h1>ParallelOrchestrator run — visualization</h1>
  <div class="meta">log: <code>{html.escape(log_path)}</code></div>
  <div class="instruction"><strong>Task</strong> ({domain}/{task_id}): {instruction}</div>
  {stats_html}
  <h2>Selector's chosen path through rounds</h2>
  {chain_html}
  <h2>Per-round rollouts</h2>
  <div class="timeline">{''.join(rounds_html)}</div>
  <h2>Legend</h2>
  <p style="font-size:13px; color:#444;">
    Each round: 2 branches run a 1-step rollout in parallel against their own
    KVM clone. The ToT selector picks one as winner; the other gets reaped.
    The winner becomes the next round's source. Branch 0 is the inherited
    source from the previous round; branch 1 is the freshly-cloned
    sub-clone created at the start of this round.
    <br><br>
    Action attribution to branches is best-effort: log lines from the two
    parallel threads aren't tagged with branch_id, so we use chronological
    order of <code>(Grounded Action)</code> markers — the first goes to
    branch 0, the second to branch 1. Re-plans within a single round can
    skew this.
  </p>
</body></html>
"""


def main(argv: List[str]) -> int:
    args = argv[1:]
    out_override = None
    if "--out" in args:
        i = args.index("--out")
        out_override = args[i + 1]
        args = args[:i] + args[i + 2:]
    if len(args) != 1:
        print("usage: visualize_run.py [--out <path>] <run.log path or result_dir>",
              file=sys.stderr)
        return 1
    arg = args[0]
    if os.path.isdir(arg):
        log_path = os.path.join(arg, "run.log")
        result_dir = arg
    else:
        log_path = arg
        result_dir = os.path.dirname(arg) or "."
    if not os.path.exists(log_path):
        print(f"run.log not found: {log_path}", file=sys.stderr)
        return 2

    rounds = parse_log(log_path)

    # Pull task summary if available.
    summary_path = os.path.join(result_dir, "trajectory_summary.json")
    task_summary = {}
    if os.path.exists(summary_path):
        import json
        try:
            with open(summary_path) as f:
                task_summary = json.load(f)
        except (OSError, PermissionError):
            pass

    out_html = render_html(rounds, task_summary, log_path)
    if out_override:
        out_path = out_override
    else:
        out_path = os.path.join(result_dir, "visualization.html")
        # If we can't write to result_dir (root-owned from sudo run), fall
        # back to the user's home directory with a name that mirrors the
        # original result_dir.
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(out_html)
            print(f"wrote {out_path}")
            return 0
        except PermissionError:
            base = os.path.basename(os.path.normpath(result_dir))
            fallback_dir = os.path.expanduser("~")
            out_path = os.path.join(fallback_dir, f"{base}.visualization.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(out_html)
    print(f"wrote {out_path}")
    print(f"  rounds: {len(rounds)}")
    if rounds:
        chain = [rounds[0].source_id]
        for r in rounds:
            if r.winner_id and r.winner_id != chain[-1]:
                chain.append(r.winner_id)
        print(f"  winner chain ({len(chain)} nodes):")
        for vm in chain:
            print(f"    - {short_id(vm)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
