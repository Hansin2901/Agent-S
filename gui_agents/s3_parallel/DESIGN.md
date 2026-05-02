# S3 Parallel Design Notes (Archived)

Status:

- This file is historical context only.
- The canonical and implementation-facing specification is `gui_agents/s3_parallel/parallel_design.md`.
- If any statement in this file conflicts with `parallel_design.md`, follow `parallel_design.md`.

Why this file is archived:

- Earlier drafts in this file assumed floor-based round budgeting (`max_steps // depth`), while the canonical design now enforces a hard selected-trajectory cap with ceil rounds and partial final round depth.
- Earlier drafts mixed sequential scaffold language with later concurrency requirements.
- Canonical spec now aligns symbol ownership, clone state boundaries, terminal action handling, VM rebinding requirements, and selector parsing/retry behavior with existing `gui_agents/s3` code paths.

Quick pointer map to canonical sections:

1. Round lifecycle pseudocode and ownership: Section 3 in `parallel_design.md`
2. Budget hard-cap and partial final round: Section 4 in `parallel_design.md`
3. Clone boundaries and `executor` state transplant: Section 6.1 in `parallel_design.md`
4. VM adapter contract (`make_branch_env`, `step`): Section 6.2 in `parallel_design.md`
5. ToT selector reuse guidance (`ComparativeJudge`, formatters): Section 6.3 in `parallel_design.md`
6. Implementation reuse checklist: Section 10 in `parallel_design.md`

Implementation rule:

- Do not implement from this archived file directly.
- Implement from `parallel_design.md` only.
