"""Single-task runner: s3_parallel ParallelOrchestrator + KVM VMInterface.

Boots one source VM, then runs `n_branches` × `depth` branch fan-out for one
task from a test meta JSON. Mirrors the wiring in `osworld_setup/s3/run_local.py`
but uses `ParallelOrchestrator` instead of the single-VM agent loop.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import sys
from typing import Dict

from dotenv import load_dotenv

from gui_agents.s3.agents.grounding import OSWorldACI
from gui_agents.s3_parallel.agents.kvm_image_manager import KVMImageManager
from gui_agents.s3_parallel.agents.kvm_vm_interface import KVMVMInterface
from gui_agents.s3_parallel.agents.parallel_orchestrator import ParallelOrchestrator

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("run_parallel_kvm")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    # Branching
    p.add_argument("--n_branches", type=int, default=2)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--max_steps", type=int, default=4)
    p.add_argument("--max_trajectory_length", type=int, default=8)

    # Task
    p.add_argument("--test_all_meta_path", type=str, required=True)
    p.add_argument("--test_config_base_dir", type=str, required=True)
    p.add_argument("--domain", type=str, default=None,
                   help="Domain to pick from the meta JSON (default: first key).")

    # KVM image manager
    p.add_argument("--kvm_base_qcow2", type=str, required=True)
    p.add_argument("--kvm_overlay_dir", type=str, required=True)
    p.add_argument("--kvm_libvirt_uri", type=str, default="qemu:///system")
    p.add_argument("--kvm_source_template_domain", type=str, default="Ubuntu0")

    # Screen
    p.add_argument("--screen_width", type=int, default=1920)
    p.add_argument("--screen_height", type=int, default=1080)
    p.add_argument("--require_a11y_tree", action="store_true")

    # Worker / ToT model
    p.add_argument("--model_provider", type=str, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--model_url", type=str, default="")
    p.add_argument("--model_api_key", type=str, default="")
    p.add_argument("--model_temperature", type=float, default=None)

    # Grounding model
    p.add_argument("--ground_provider", type=str, required=True)
    p.add_argument("--ground_url", type=str, required=True)
    p.add_argument("--ground_api_key", type=str, default="")
    p.add_argument("--ground_model", type=str, required=True)
    p.add_argument("--grounding_width", type=int, required=True)
    p.add_argument("--grounding_height", type=int, required=True)

    # Output
    p.add_argument("--result_dir", type=str, required=True)

    return p.parse_args()


def _pick_task(meta_path: str, domain: str | None):
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if domain is None:
        domain = next(iter(meta.keys()))
    task_ids = meta[domain]
    if not task_ids:
        raise ValueError(f"no tasks for domain {domain} in {meta_path}")
    return domain, task_ids[0]


def _load_task_config(base_dir: str, domain: str, task_id: str) -> Dict:
    path = os.path.join(base_dir, "examples", domain, f"{task_id}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _grounding_factory(args, screen_size):
    engine_params = {
        "engine_type": args.model_provider,
        "model": args.model,
        "base_url": args.model_url,
        "api_key": args.model_api_key,
        "temperature": args.model_temperature,
    }
    grounding_engine = {
        "engine_type": args.ground_provider,
        "model": args.ground_model,
        "base_url": args.ground_url,
        "api_key": args.ground_api_key,
        "grounding_width": args.grounding_width,
        "grounding_height": args.grounding_height,
    }

    def factory():
        return OSWorldACI(
            env=None,  # `bind_vm_to_agent` sets this per-branch.
            platform="linux",
            engine_params_for_generation=engine_params,
            engine_params_for_grounding=grounding_engine,
            width=screen_size[0],
            height=screen_size[1],
        )

    return factory, engine_params


def main() -> int:
    args = _parse_args()
    os.makedirs(args.result_dir, exist_ok=True)

    domain, task_id = _pick_task(args.test_all_meta_path, args.domain)
    task_cfg = _load_task_config(args.test_config_base_dir, domain, task_id)
    instruction = task_cfg["instruction"]
    logger.info("Task: domain=%s id=%s", domain, task_id)
    logger.info("Instruction: %s", instruction)

    image_mgr = KVMImageManager(
        base_qcow2=args.kvm_base_qcow2,
        overlay_dir=args.kvm_overlay_dir,
        libvirt_uri=args.kvm_libvirt_uri,
        source_template_domain=args.kvm_source_template_domain,
    )
    vm_interface = KVMVMInterface(
        image_manager=image_mgr,
        require_a11y_tree=args.require_a11y_tree,
    )

    factory, engine_params = _grounding_factory(
        args, (args.screen_width, args.screen_height)
    )
    tot_engine_params = dict(engine_params)

    orchestrator = ParallelOrchestrator(
        n_branches=args.n_branches,
        depth=args.depth,
        max_steps=args.max_steps,
        tot_engine_params=tot_engine_params,
        worker_engine_params=engine_params,
        grounding_agent_factory=factory,
        grounding_agent_factory_kwargs={},
        platform="linux",
        max_trajectory_length=args.max_trajectory_length,
        enable_reflection=True,
        vm_interface=vm_interface,
    )

    started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    try:
        trajectory = orchestrator.run(instruction)
    except Exception:
        logger.exception("orchestrator.run raised")
        raise

    finished_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    summary = {
        "task_id": task_id,
        "domain": domain,
        "instruction": instruction,
        "started_at": started_at,
        "finished_at": finished_at,
        "is_done": trajectory.is_done if trajectory is not None else False,
        "is_failed": trajectory.is_failed if trajectory is not None else False,
        "n_steps": len(trajectory.steps) if trajectory is not None else 0,
        "actions": [
            step.action_code for step in (trajectory.steps if trajectory else [])
        ],
        "branch_id": trajectory.branch_id if trajectory is not None else None,
    }
    summary_path = os.path.join(args.result_dir, "trajectory_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote summary -> %s", summary_path)
    logger.info("Done. is_done=%s is_failed=%s steps=%d",
                summary["is_done"], summary["is_failed"], summary["n_steps"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
