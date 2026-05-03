import argparse
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone


SCRIPT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "osworld_setup", "s3", "run_parallel_docker.py",
)


def _load_module():
    spec = importlib.util.spec_from_file_location("rpd_under_test", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rpd = _load_module()

    def _args(self, **overrides) -> argparse.Namespace:
        defaults = dict(
            num_parallel=2,
            path_to_vm="/tmp/osworld-placeholder.qcow2",
            result_dir_prefix="./results",
            status_poll_sec=30.0,
            rollout_idle_timeout_sec=900.0,
            rollout_max_retries=1,
            test_all_meta_path="/tmp/test_meta.json",
            test_config_base_dir="evaluation_examples",
            domain="all",
            headless=True,
            action_space="pyautogui",
            observation_type="screenshot_a11y_tree",
            screen_width=1024,
            screen_height=768,
            sleep_after_execution=3.0,
            max_steps=15,
            max_trajectory_length=3,
            model="gpt-4o",
            model_provider="openai",
            model_url="",
            model_api_key="",
            model_temperature=None,
            enable_memory_profiling=True,
            memory_sample_interval_sec=5.0,
            memory_file_name="memory_metrics.json",
            run_memory_file_name="run_memory_summary.json",
            memory_subdir="memory",
            enable_latency_profiling=True,
            latency_file_name="latency_metrics.json",
            run_latency_file_name="run_latency_summary.json",
            latency_subdir="latency",
            ground_provider="vllm",
            ground_url="http://localhost:8000/v1",
            ground_api_key="",
            ground_model="ui-tars",
            grounding_width=1024,
            grounding_height=768,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    # worker_label ---------------------------------------------------------
    def test_worker_label(self):
        self.assertEqual(self.rpd.worker_label(0), "worker_0")
        self.assertEqual(self.rpd.worker_label(5), "worker_5")

    # build_cmd ------------------------------------------------------------
    def test_build_cmd_uses_docker_provider(self):
        cmd = self.rpd.build_cmd(0, "./results_0", self._args())
        self.assertIn("--provider_name", cmd)
        self.assertEqual(cmd[cmd.index("--provider_name") + 1], "docker")
        self.assertIn("--path_to_vm", cmd)
        self.assertEqual(
            cmd[cmd.index("--path_to_vm") + 1], "/tmp/osworld-placeholder.qcow2"
        )
        self.assertIn("--result_dir", cmd)
        self.assertEqual(cmd[cmd.index("--result_dir") + 1], "./results_0")
        # Default args have domain="all", so --domain must NOT be present.
        self.assertNotIn("--domain", cmd)

    def test_build_cmd_omits_unset_optionals(self):
        cmd = self.rpd.build_cmd(1, "./r", self._args(model_url="", model_api_key=""))
        self.assertNotIn("--model_url", cmd)
        self.assertNotIn("--model_api_key", cmd)

    def test_build_cmd_passes_optionals_when_set(self):
        cmd = self.rpd.build_cmd(
            1, "./r",
            self._args(
                model_url="https://api.example/v1",
                model_api_key="sk-x",
                model_temperature=0.7,
                ground_api_key="gk",
                domain="libreoffice_calc",
            ),
        )
        self.assertIn("--model_url", cmd)
        self.assertEqual(cmd[cmd.index("--model_url") + 1], "https://api.example/v1")
        self.assertIn("--model_api_key", cmd)
        self.assertIn("--model_temperature", cmd)
        self.assertEqual(cmd[cmd.index("--model_temperature") + 1], "0.7")
        self.assertIn("--ground_api_key", cmd)
        self.assertIn("--domain", cmd)
        self.assertEqual(cmd[cmd.index("--domain") + 1], "libreoffice_calc")

    def test_build_cmd_includes_profiling_flags_by_default(self):
        cmd = self.rpd.build_cmd(0, "./r", self._args())
        self.assertIn("--enable_memory_profiling", cmd)
        self.assertIn("--enable_latency_profiling", cmd)

    def test_build_cmd_omits_profiling_when_disabled(self):
        cmd = self.rpd.build_cmd(
            0, "./r",
            self._args(enable_memory_profiling=False, enable_latency_profiling=False),
        )
        self.assertNotIn("--enable_memory_profiling", cmd)
        self.assertNotIn("--enable_latency_profiling", cmd)

    def test_build_cmd_omits_headless_when_false(self):
        cmd = self.rpd.build_cmd(0, "./r", self._args(headless=False))
        self.assertNotIn("--headless", cmd)

    # child_env ------------------------------------------------------------
    def test_child_env_sets_default_image_when_missing(self):
        env = self.rpd.child_env(parent_env={"PATH": "/x"})
        self.assertEqual(env["OSWORLD_DOCKER_IMAGE"], self.rpd.DEFAULT_DOCKER_IMAGE)
        self.assertEqual(env["PATH"], "/x")

    def test_child_env_preserves_caller_image(self):
        env = self.rpd.child_env(parent_env={"OSWORLD_DOCKER_IMAGE": "custom:tag"})
        self.assertEqual(env["OSWORLD_DOCKER_IMAGE"], "custom:tag")

    def test_child_env_forwards_proxy_config(self):
        env = self.rpd.child_env(parent_env={"PROXY_CONFIG_FILE": "/cfg.json"})
        self.assertEqual(env["PROXY_CONFIG_FILE"], "/cfg.json")

    # progress reading -----------------------------------------------------
    def test_read_rollout_progress_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(self.rpd.read_rollout_progress(d))

    def test_read_rollout_progress_valid(self):
        with tempfile.TemporaryDirectory() as d:
            payload = {"state": "running", "task_index": 1}
            with open(os.path.join(d, ".rollout_progress.json"), "w") as f:
                json.dump(payload, f)
            got = self.rpd.read_rollout_progress(d)
            self.assertEqual(got["state"], "running")
            self.assertEqual(got["task_index"], 1)

    def test_read_rollout_progress_invalid_json(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, ".rollout_progress.json"), "w") as f:
                f.write("{not json")
            self.assertIsNone(self.rpd.read_rollout_progress(d))

    # format helpers -------------------------------------------------------
    def test_format_progress_line_initializing(self):
        line = self.rpd.format_progress_line(2, None)
        self.assertIn("[2]", line)
        self.assertIn("worker_2", line)
        self.assertIn("initializing", line)

    def test_format_progress_line_running(self):
        progress = {
            "state": "running",
            "task_index": 1,
            "task_total": 3,
            "step_index": 4,
            "step_total": 15,
            "domain": "libreoffice_calc",
            "example_id": "abc-123",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        line = self.rpd.format_progress_line(0, progress)
        self.assertIn("worker_0", line)
        self.assertIn("1/3", line)
        self.assertIn("4/15", line)
        self.assertIn("libreoffice_calc/abc-123", line)
        self.assertIn("running", line)

    def test_parse_updated_at_handles_naive_iso(self):
        ts = self.rpd._parse_updated_at("2026-01-01T00:00:00")
        self.assertIsNotNone(ts)
        self.assertGreater(ts, 0)

    def test_parse_updated_at_returns_none_for_garbage(self):
        self.assertIsNone(self.rpd._parse_updated_at("not-a-date"))
        self.assertIsNone(self.rpd._parse_updated_at(None))

    def test_format_age_seconds_handles_none(self):
        self.assertEqual(self.rpd._format_age_seconds(None), "?")

    def test_format_age_seconds_handles_garbage(self):
        self.assertEqual(self.rpd._format_age_seconds("not-a-date"), "?")

    def test_format_age_seconds_returns_seconds_suffix(self):
        from datetime import datetime, timezone
        recent = datetime.now(timezone.utc).isoformat()
        out = self.rpd._format_age_seconds(recent)
        self.assertTrue(out.endswith("s"))

    # read_score -----------------------------------------------------------
    def test_read_score_empty_dir(self):
        with tempfile.TemporaryDirectory() as d:
            count, total = self.rpd.read_score(d, "pyautogui", "screenshot", "gpt-4o")
            self.assertEqual(count, 0)
            self.assertEqual(total, 0.0)

    def test_read_score_aggregates_result_files(self):
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "pyautogui", "screenshot", "gpt-4o", "domain_x")
            os.makedirs(os.path.join(base, "ex1"))
            os.makedirs(os.path.join(base, "ex2"))
            with open(os.path.join(base, "ex1", "result.txt"), "w") as f:
                f.write("1.0")
            with open(os.path.join(base, "ex2", "result.txt"), "w") as f:
                f.write("0.0")
            count, total = self.rpd.read_score(d, "pyautogui", "screenshot", "gpt-4o")
            self.assertEqual(count, 2)
            self.assertEqual(total, 1.0)


if __name__ == "__main__":
    unittest.main()
