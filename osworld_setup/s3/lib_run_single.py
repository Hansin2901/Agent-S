import datetime
import json
import logging
import os
import time
from typing import *
from wrapt_timeout_decorator import *

logger = logging.getLogger("desktopenv.experiment")


def run_single_example(
    agent,
    env,
    example,
    max_steps,
    instruction,
    args,
    example_result_dir,
    scores,
    current_task_index: int | None = None,
    total_tasks: int | None = None,
    domain: str | None = None,
    example_id: str | None = None,
    progress_callback=None,
):
    profiling_enabled = getattr(args, "enable_latency_profiling", False)
    latency_file_name = getattr(args, "latency_file_name", "latency_metrics.json")
    latency_subdir = getattr(args, "latency_subdir", "latency")
    task_id = example.get("id", "") if isinstance(example, dict) else ""

    task_start_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    task_t0 = time.perf_counter()

    # Defaults are kept as None so failed/partial runs can still emit useful metrics.
    agent_reset_latency_sec = None
    vm_reset_startup_latency_sec = None
    first_obs_latency_sec = None
    explicit_wait_latency_sec = None
    warmup_total_latency_sec = None

    step_latencies = []
    action_latencies = []
    task_status = "success"
    task_error = None
    result = None
    latency_metrics = None

    def _emit_progress(state: str, step_index: int | None = None, action: str | None = None):
        if progress_callback is None:
            return
        payload = {
            "state": state,
            "task_index": current_task_index,
            "task_total": total_tasks,
            "step_index": step_index,
            "step_total": max_steps,
            "domain": domain,
            "example_id": example_id or task_id,
            "action": action,
        }
        try:
            progress_callback(payload)
        except Exception as callback_error:
            logger.debug("Progress callback failed: %s", callback_error)

    runtime_logger = setup_logger(example, example_result_dir)
    try:
        warmup_t0 = time.perf_counter()

        agent_reset_t0 = time.perf_counter()
        try:
            agent.reset(runtime_logger)
        except Exception:
            agent.reset()
        agent_reset_latency_sec = time.perf_counter() - agent_reset_t0

        vm_reset_t0 = time.perf_counter()
        env.reset(task_config=example)
        vm_reset_startup_latency_sec = time.perf_counter() - vm_reset_t0

        wait_t0 = time.perf_counter()
        time.sleep(60)  # Wait for the environment to be ready
        explicit_wait_latency_sec = time.perf_counter() - wait_t0

        first_obs_t0 = time.perf_counter()
        obs = env._get_obs()  # Get the initial observation
        first_obs_latency_sec = time.perf_counter() - first_obs_t0
        warmup_total_latency_sec = time.perf_counter() - warmup_t0

        initial_screenshot = obs.get("screenshot")
        if initial_screenshot is not None:
            with open(os.path.join(example_result_dir, "step_0.png"), "wb") as _f:
                _f.write(initial_screenshot)
        else:
            logger.warning("Initial observation has no screenshot; skipping step_0.png write.")

        with open(
            os.path.join(example_result_dir, "instruction.txt"), "w", encoding="utf-8"
        ) as f:
            f.write(instruction)

        _emit_progress("running", step_index=0)

        done = False
        step_idx = 0
        # env.controller.start_recording()
        while not done and step_idx < max_steps:
            turn_t0 = time.perf_counter()

            decision_t0 = time.perf_counter()
            response, actions = agent.predict(instruction, obs)
            decision_latency_sec = time.perf_counter() - decision_t0

            execution_total_latency_sec = 0.0
            actions_in_turn = len(actions)

            for action_idx, action in enumerate(actions):
                action_timestamp = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
                logger.info("Step %d: %s", step_idx + 1, action)

                execution_t0 = time.perf_counter()
                obs, reward, done, info = env.step(action, args.sleep_after_execution)
                action_execution_latency_sec = time.perf_counter() - execution_t0
                execution_total_latency_sec += action_execution_latency_sec
                _emit_progress("running", step_index=step_idx + 1, action=str(action))

                logger.info("Reward: %.2f", reward)
                logger.info("Done: %s", done)
                # Save screenshot and trajectory information
                screenshot_file = f"step_{step_idx + 1}_{action_timestamp}.png"
                screenshot_bytes = obs.get("screenshot")
                if screenshot_bytes is not None:
                    with open(
                        os.path.join(example_result_dir, screenshot_file),
                        "wb",
                    ) as _f:
                        _f.write(screenshot_bytes)
                else:
                    logger.warning(
                        "Observation screenshot is None at step %d; skipping screenshot write.",
                        step_idx + 1,
                    )
                    screenshot_file = None

                response.update(
                    {
                        "step_num": step_idx + 1,
                        "action_timestamp": action_timestamp,
                        "action": action,
                        "reward": reward,
                        "done": done,
                        "info": info,
                        "screenshot_file": screenshot_file,
                    }
                )

                if profiling_enabled:
                    action_latencies.append(
                        {
                            "step_num": step_idx + 1,
                            "action_timestamp": action_timestamp,
                            "action_index_in_turn": action_idx + 1,
                            "actions_in_turn": actions_in_turn,
                            "decision_latency_sec": decision_latency_sec,
                            "action_execution_latency_sec": action_execution_latency_sec,
                            "execution_total_latency_sec": execution_total_latency_sec,
                            "screenshot_file": f"step_{step_idx + 1}_{action_timestamp}.png",
                        }
                    )

                with open(
                    os.path.join(example_result_dir, "traj.jsonl"), "a", encoding="utf-8"
                ) as f:
                    f.write(json.dumps(response, ensure_ascii=False))
                    f.write("\n")
                if done:
                    logger.info("The episode is done.")
                    _emit_progress("done", step_index=step_idx + 1, action=str(action))
                    break

            turn_end_to_end_latency_sec = time.perf_counter() - turn_t0
            step_latencies.append(
                {
                    "step_num": step_idx + 1,
                    "decision_latency_sec": decision_latency_sec,
                    "execution_total_latency_sec": execution_total_latency_sec,
                    "turn_end_to_end_latency_sec": turn_end_to_end_latency_sec,
                    "actions_in_turn": actions_in_turn,
                }
            )

            step_idx += 1

        result = env.evaluate()
        logger.info("Result: %.2f", result)
        _emit_progress("task_succeeded", step_index=step_idx)
        scores.append(result)
        with open(
            os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8"
        ) as f:
            f.write(f"{result}\n")
        # env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))

    except Exception as e:
        task_status = "failed"
        task_error = str(e)
        _emit_progress("task_failed", step_index=step_idx if "step_idx" in locals() else 0)
        raise
    finally:
        task_end_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        task_end_to_end_latency_sec = time.perf_counter() - task_t0

        if profiling_enabled:
            try:
                turn_lat_values = [
                    x["turn_end_to_end_latency_sec"] for x in step_latencies
                ]
                action_exec_values = [
                    x["action_execution_latency_sec"] for x in action_latencies
                ]

                latency_metrics = {
                    "status": task_status,
                    "task_error": task_error,
                    "task_id": task_id,
                    "task_end_to_end_latency_sec": task_end_to_end_latency_sec,
                    "vm_reset_startup_latency_sec": vm_reset_startup_latency_sec,
                    "warmup": {
                        "agent_reset_latency_sec": agent_reset_latency_sec,
                        "env_reset_and_first_obs_latency_sec": (
                            (vm_reset_startup_latency_sec or 0.0)
                            + (first_obs_latency_sec or 0.0)
                        )
                        if vm_reset_startup_latency_sec is not None
                        or first_obs_latency_sec is not None
                        else None,
                        "first_obs_latency_sec": first_obs_latency_sec,
                        "explicit_wait_latency_sec": explicit_wait_latency_sec,
                        "warmup_total_latency_sec": warmup_total_latency_sec,
                    },
                    "steps": {
                        "count": len(step_latencies),
                        "total_step_end_to_end_latency_sec": sum(turn_lat_values),
                        "avg_step_end_to_end_latency_sec": (
                            sum(turn_lat_values) / len(turn_lat_values)
                            if turn_lat_values
                            else None
                        ),
                        "min_step_end_to_end_latency_sec": (
                            min(turn_lat_values) if turn_lat_values else None
                        ),
                        "max_step_end_to_end_latency_sec": (
                            max(turn_lat_values) if turn_lat_values else None
                        ),
                        "per_step": step_latencies,
                    },
                    "actions": {
                        "count": len(action_latencies),
                        "total_action_execution_latency_sec": sum(action_exec_values),
                        "avg_action_execution_latency_sec": (
                            sum(action_exec_values) / len(action_exec_values)
                            if action_exec_values
                            else None
                        ),
                        "min_action_execution_latency_sec": (
                            min(action_exec_values) if action_exec_values else None
                        ),
                        "max_action_execution_latency_sec": (
                            max(action_exec_values) if action_exec_values else None
                        ),
                        "per_action": action_latencies,
                    },
                    "timestamps": {
                        "task_start_iso": task_start_iso,
                        "task_end_iso": task_end_iso,
                    },
                    "result": result,
                }

                relative_example_path = os.path.relpath(
                    example_result_dir, args.result_dir
                )
                latency_example_dir = os.path.join(
                    args.result_dir,
                    latency_subdir,
                    relative_example_path,
                )
                os.makedirs(latency_example_dir, exist_ok=True)

                with open(
                    os.path.join(latency_example_dir, latency_file_name),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(latency_metrics, f, indent=2)
            except Exception as profiling_error:
                logger.warning(
                    "Latency profiling failed for task %s: %s",
                    task_id,
                    profiling_error,
                )

    if profiling_enabled:
        return latency_metrics
    return None



def setup_logger(example, example_result_dir):
    runtime_logger = logging.getLogger(f"desktopenv.example.{example['id']}")
    runtime_logger.setLevel(logging.DEBUG)
    runtime_logger.addHandler(
        logging.FileHandler(os.path.join(example_result_dir, "runtime.log"))
    )
    return runtime_logger
