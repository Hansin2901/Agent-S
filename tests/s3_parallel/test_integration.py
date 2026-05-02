import importlib
import unittest
from unittest.mock import patch

from gui_agents.s3_parallel.agents.vm_interface import VMHandle


class MinimalGroundingAgent:
    def __init__(self):
        self.env = None
        self.obs = None
        self.last_code_agent_result = None


class ScriptedBranchAgent:
    instances = []
    next_id = 0

    def __init__(self, *args, **kwargs):
        self.instance_id = ScriptedBranchAgent.next_id
        ScriptedBranchAgent.next_id += 1
        ScriptedBranchAgent.instances.append(self)
        self.grounding_agent = MinimalGroundingAgent()
        self.history = []
        self.branch_id = None

    def clone(self):
        clone = ScriptedBranchAgent()
        clone.history = list(self.history)
        return clone

    def predict(self, instruction, observation):
        record = {
            "instruction": instruction,
            "branch_id": self.branch_id,
            "vm_id": observation["vm_id"],
        }
        self.history.append(record)
        action_code = (
            f"agent-{self.instance_id}-branch-{self.branch_id}-"
            f"vm-{observation['vm_id']}-step-{len(self.history)}"
        )
        return {
            "plan": f"plan from agent {self.instance_id}",
            "reflection": f"history {len(self.history)}",
        }, [action_code]


class BranchOneRaisesAgent(ScriptedBranchAgent):
    def clone(self):
        clone = BranchOneRaisesAgent()
        clone.history = list(self.history)
        return clone

    def predict(self, instruction, observation):
        if self.branch_id == 1:
            raise RuntimeError("branch one boom")
        return super().predict(instruction, observation)


class RecordingVMInterface:
    def __init__(self):
        self.next_id = 0
        self.clone_calls = []
        self.shutdown_calls = []
        self.step_calls = []
        self.observations = {}

    def _new_handle(self):
        handle = VMHandle(f"vm-{self.next_id}")
        self.next_id += 1
        self.observations[handle.vm_id] = {
            "screenshot": f"initial-{handle.vm_id}".encode()
        }
        return handle

    def spawn_vms(self, n):
        return [self._new_handle() for _ in range(n)]

    def clone_vm(self, handle, n):
        self.clone_calls.append((handle, n))
        return [self._new_handle() for _ in range(n)]

    def make_branch_env(self, handle):
        return {"handle": handle}

    def get_observation(self, handle):
        observation = self.observations[handle.vm_id]
        return {
            "screenshot": observation["screenshot"],
            "vm_id": handle.vm_id,
        }

    def step(self, handle, action_code):
        self.step_calls.append((handle, action_code))
        step_number = sum(
            1 for step_handle, _ in self.step_calls if step_handle == handle
        )
        observation = {"screenshot": f"after-{handle.vm_id}-{step_number}".encode()}
        self.observations[handle.vm_id] = observation
        return self.get_observation(handle), 0.0, False, {}

    def shutdown_vms(self, handles):
        self.shutdown_calls.append(list(handles))


class RecordingSelector:
    def __init__(self, choices):
        self.choices = list(choices)
        self.calls = []

    def select_trajectory(self, instruction, trajectories):
        self.calls.append(
            {
                "instruction": instruction,
                "branch_ids": [trajectory.branch_id for trajectory in trajectories],
                "trajectories": trajectories,
            }
        )
        return self.choices.pop(0)


class S3ParallelIntegrationTests(unittest.TestCase):
    def setUp(self):
        ScriptedBranchAgent.instances = []
        ScriptedBranchAgent.next_id = 0

    def make_orchestrator(self, branch_cls, selector, vm_interface, **overrides):
        parallel_module = importlib.import_module(
            "gui_agents.s3_parallel.agents.parallel_orchestrator"
        )
        config = {
            "n_branches": 3,
            "depth": 1,
            "max_steps": 2,
            "tot_engine_params": {"engine_type": "judge"},
            "worker_engine_params": {"engine_type": "worker"},
            "grounding_agent_factory": MinimalGroundingAgent,
            "grounding_agent_factory_kwargs": {},
            "platform": "linux",
            "vm_interface": vm_interface,
        }
        config.update(overrides)

        branch_patch = patch.object(parallel_module, "BranchAgent", branch_cls)
        selector_patch = patch.object(
            parallel_module, "ToTAgent", return_value=selector
        )
        branch_patch.start()
        selector_patch.start()
        self.addCleanup(branch_patch.stop)
        self.addCleanup(selector_patch.stop)

        return parallel_module.ParallelOrchestrator(**config)

    def test_run_carries_selected_branch_and_vm_across_rounds(self):
        selector = RecordingSelector(choices=[2, 1])
        vm_interface = RecordingVMInterface()
        orchestrator = self.make_orchestrator(
            ScriptedBranchAgent,
            selector,
            vm_interface,
        )

        final_trajectory = orchestrator.run("complete the task")

        self.assertEqual(final_trajectory.branch_id, 0)
        self.assertEqual(
            [call["branch_ids"] for call in selector.calls],
            [[0, 1, 2], [0, 1, 2]],
        )
        self.assertEqual(
            vm_interface.clone_calls,
            [(VMHandle("vm-0"), 2), (VMHandle("vm-1"), 2)],
        )
        self.assertEqual(
            vm_interface.shutdown_calls,
            [
                [VMHandle("vm-0"), VMHandle("vm-2")],
                [VMHandle("vm-3"), VMHandle("vm-4")],
                [VMHandle("vm-1")],
            ],
        )

        carried_histories = [
            branch.history
            for branch in ScriptedBranchAgent.instances
            if [entry["branch_id"] for entry in branch.history] == [1, 0]
        ]
        self.assertEqual(len(carried_histories), 1)
        self.assertEqual(
            [entry["vm_id"] for entry in carried_histories[0]],
            ["vm-1", "vm-1"],
        )

    def test_run_isolates_branch_exceptions_and_preserves_lifecycle_cleanup(self):
        selector = RecordingSelector(choices=[2])
        vm_interface = RecordingVMInterface()
        orchestrator = self.make_orchestrator(
            BranchOneRaisesAgent,
            selector,
            vm_interface,
            max_steps=1,
        )

        with self.assertLogs(
            "gui_agents.s3_parallel.agents.parallel_orchestrator", level="WARNING"
        ) as logs:
            final_trajectory = orchestrator.run("complete the task")

        self.assertTrue(final_trajectory.is_failed)
        self.assertEqual(final_trajectory.branch_id, 1)
        self.assertEqual(
            final_trajectory.steps[0].action_code,
            "# branch_exception: RuntimeError",
        )
        self.assertEqual(final_trajectory.steps[0].reflection, "branch one boom")
        self.assertTrue(any("branch worker 1 raised" in line for line in logs.output))
        self.assertEqual(len(selector.calls), 1)

        trajectories = selector.calls[0]["trajectories"]
        self.assertEqual(
            [trajectory.branch_id for trajectory in trajectories],
            [0, 1, 2],
        )
        self.assertFalse(trajectories[0].is_failed)
        self.assertTrue(trajectories[1].is_failed)
        self.assertFalse(trajectories[2].is_failed)
        self.assertEqual(
            vm_interface.shutdown_calls,
            [[VMHandle("vm-0"), VMHandle("vm-2")], [VMHandle("vm-1")]],
        )


if __name__ == "__main__":
    unittest.main()
