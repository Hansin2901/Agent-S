import importlib
import random
import unittest
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import FrozenInstanceError, is_dataclass
from unittest.mock import Mock, patch

from gui_agents.s3_parallel.agents.vm_interface import VMHandle


def import_module(testcase, module_name):
    try:
        return importlib.import_module(module_name)
    except Exception as exc:
        testcase.fail(f"Expected importable module {module_name!r}: {exc!r}")


def import_attr(testcase, module_name, attr_name):
    module = import_module(testcase, module_name)

    try:
        return getattr(module, attr_name)
    except AttributeError:
        testcase.fail(f"Expected {module_name!r} to expose {attr_name!r}")


class FakeLLMAgent:
    def __init__(self, label):
        self.messages = [
            {"role": "system", "content": [{"type": "text", "text": label}]}
        ]
        self.system_prompt = f"{label} prompt"


class FakeExecutor:
    def __init__(self):
        self.generator_agent = FakeLLMAgent("generator")
        self.reflection_agent = FakeLLMAgent("reflection")
        self.turn_count = 4
        self.worker_history = [{"action": "source"}]
        self.reflections = ["looked good"]
        self.screenshot_inputs = [b"shot"]
        self.cost_this_turn = 1.25
        self.max_trajectory_length = 9
        self.enable_reflection = True
        self.temperature = 0.42
        self.use_thinking = True


class FakeGroundingAgent:
    def __init__(self, env=None, nested=None):
        self.env = env
        self.nested = nested
        self.notes = [{"note": "source"}]
        self.current_task_instruction = {"task": "source"}
        self.obs = {"screenshot": b"old"}
        self.last_code_agent_result = {"result": "old"}


def fake_agent_s3_init(
    self,
    worker_engine_params,
    grounding_agent,
    platform="linux",
    max_trajectory_length=8,
    enable_reflection=True,
):
    self.worker_engine_params = worker_engine_params
    self.grounding_agent = grounding_agent
    self.platform = platform
    self.max_trajectory_length = max_trajectory_length
    self.enable_reflection = enable_reflection
    self.executor = FakeExecutor()


class MinimalGroundingAgent:
    def __init__(self, env=None, nested=None):
        self.env = env
        self.nested = nested
        self.notes = []
        self.obs = None
        self.current_task_instruction = None
        self.last_code_agent_result = None


class RecordingVMInterface:
    def __init__(self):
        self.next_id = 0
        self.spawn_calls = []
        self.clone_calls = []
        self.shutdown_calls = []
        self.make_branch_env_calls = []
        self.get_observation_calls = []

    def _new_handle(self):
        handle = VMHandle(f"vm-{self.next_id}")
        self.next_id += 1
        return handle

    def spawn_vms(self, n):
        self.spawn_calls.append(n)
        return [self._new_handle() for _ in range(n)]

    def clone_vm(self, handle, n):
        self.clone_calls.append((handle, n))
        return [self._new_handle() for _ in range(n)]

    def make_branch_env(self, handle):
        self.make_branch_env_calls.append(handle)
        return {"env_for": handle.vm_id}

    def get_observation(self, handle):
        self.get_observation_calls.append(handle)
        return {"screenshot": f"obs-{handle.vm_id}".encode()}

    def step(self, handle, action_code):
        return {"screenshot": f"after-{handle.vm_id}".encode()}, 0.0, False, {}

    def shutdown_vms(self, handles):
        self.shutdown_calls.append(list(handles))


class CloneableBranch:
    next_id = 0

    def __init__(self, *args, **kwargs):
        self.branch_instance_id = CloneableBranch.next_id
        CloneableBranch.next_id += 1
        self.grounding_agent = MinimalGroundingAgent()
        self.clone_calls = 0

    def clone(self):
        self.clone_calls += 1
        clone = CloneableBranch()
        clone.grounding_agent.notes = list(self.grounding_agent.notes)
        return clone


class S3ParallelLayoutTests(unittest.TestCase):
    def test_expected_modules_are_importable(self):
        module_names = [
            "gui_agents.s3_parallel",
            "gui_agents.s3_parallel.core",
            "gui_agents.s3_parallel.core.trajectory",
            "gui_agents.s3_parallel.memory",
            "gui_agents.s3_parallel.memory.tot_prompts",
            "gui_agents.s3_parallel.agents",
            "gui_agents.s3_parallel.agents.branch_agent",
            "gui_agents.s3_parallel.agents.vm_interface",
            "gui_agents.s3_parallel.agents.tot_agent",
            "gui_agents.s3_parallel.agents.parallel_orchestrator",
        ]

        for module_name in module_names:
            with self.subTest(module_name=module_name):
                try:
                    importlib.import_module(module_name)
                except Exception as exc:
                    self.fail(f"Expected importable module {module_name!r}: {exc!r}")


class TrajectoryContractTests(unittest.TestCase):
    def test_trajectory_dataclasses_are_plain_mutable_state_containers(self):
        TrajectoryStep = import_attr(
            self, "gui_agents.s3_parallel.core.trajectory", "TrajectoryStep"
        )
        Trajectory = import_attr(
            self, "gui_agents.s3_parallel.core.trajectory", "Trajectory"
        )

        self.assertTrue(is_dataclass(TrajectoryStep))
        self.assertTrue(is_dataclass(Trajectory))

        step = TrajectoryStep(
            turn_count=3,
            screenshot=b"before",
            action_code="pyautogui.click(1, 2)",
            plan="click the button",
            reflection=None,
        )
        trajectory = Trajectory(
            branch_id=7,
            initial_screenshot=b"initial",
            steps=[],
            final_screenshot=None,
            is_done=False,
            is_failed=False,
        )

        trajectory.steps.append(step)
        trajectory.is_done = True
        trajectory.final_screenshot = b"after"

        self.assertEqual(trajectory.branch_id, 7)
        self.assertEqual(trajectory.steps, [step])
        self.assertEqual(trajectory.final_screenshot, b"after")
        self.assertTrue(trajectory.is_done)
        self.assertFalse(trajectory.is_failed)


class VMInterfaceContractTests(unittest.TestCase):
    def test_vm_handle_is_a_frozen_hashable_dataclass(self):
        VMHandle = import_attr(
            self, "gui_agents.s3_parallel.agents.vm_interface", "VMHandle"
        )

        self.assertTrue(is_dataclass(VMHandle))
        handle = VMHandle("vm-1")
        self.assertEqual(handle.vm_id, "vm-1")
        self.assertEqual({handle: "bound"}[VMHandle("vm-1")], "bound")
        with self.assertRaises(FrozenInstanceError):
            handle.vm_id = "mutated"

    def test_vm_interface_cannot_be_instantiated_directly(self):
        VMInterface = import_attr(
            self, "gui_agents.s3_parallel.agents.vm_interface", "VMInterface"
        )

        with self.assertRaises(TypeError):
            VMInterface()


class BranchAgentCloneTests(unittest.TestCase):
    def test_branch_agent_resolves_default_platform_at_construction_time(self):
        branch_module = import_module(
            self, "gui_agents.s3_parallel.agents.branch_agent"
        )
        BranchAgent = import_attr(
            self, "gui_agents.s3_parallel.agents.branch_agent", "BranchAgent"
        )

        with patch.object(branch_module.AgentS3, "__init__", fake_agent_s3_init):
            with patch.object(
                branch_module.platform_module, "system", return_value="Darwin"
            ):
                agent = BranchAgent(
                    worker_engine_params={"model": "fake"},
                    grounding_agent_factory=MinimalGroundingAgent,
                    grounding_agent_factory_kwargs={"env": None},
                )

        self.assertEqual(agent.platform, "darwin")
        self.assertIsNone(agent.branch_id)

    def test_branch_agent_initializes_grounding_agent_from_factory_kwargs(self):
        branch_module = import_module(
            self, "gui_agents.s3_parallel.agents.branch_agent"
        )
        BranchAgent = import_attr(
            self, "gui_agents.s3_parallel.agents.branch_agent", "BranchAgent"
        )
        constructed_kwargs = []

        class RecordingGroundingAgent(FakeGroundingAgent):
            def __init__(self, **kwargs):
                constructed_kwargs.append(kwargs)
                super().__init__(**kwargs)

        factory_kwargs = {"env": None, "nested": {"items": []}}

        with patch.object(branch_module.AgentS3, "__init__", fake_agent_s3_init):
            agent = BranchAgent(
                worker_engine_params={"model": "fake"},
                grounding_agent_factory=RecordingGroundingAgent,
                grounding_agent_factory_kwargs=factory_kwargs,
                platform="linux",
                max_trajectory_length=9,
                enable_reflection=False,
            )

        self.assertEqual(constructed_kwargs, [{"env": None, "nested": {"items": []}}])
        self.assertIsInstance(agent.grounding_agent, RecordingGroundingAgent)
        self.assertIsNone(agent.grounding_agent.env)
        self.assertEqual(agent.platform, "linux")
        self.assertEqual(agent.max_trajectory_length, 9)
        self.assertFalse(agent.enable_reflection)
        self.assertIsNone(agent.branch_id)

        factory_kwargs["nested"]["items"].append("mutated after construction")
        clone_init = getattr(agent, "_clone_init", None)
        self.assertIsNotNone(clone_init)
        self.assertIs(clone_init["grounding_agent_factory"], RecordingGroundingAgent)
        self.assertEqual(
            clone_init["grounding_agent_factory_kwargs"],
            {"env": None, "nested": {"items": []}},
        )

    def test_clone_deepcopies_persistent_state_and_resets_runtime_bindings(self):
        branch_module = import_module(
            self, "gui_agents.s3_parallel.agents.branch_agent"
        )
        BranchAgent = import_attr(
            self, "gui_agents.s3_parallel.agents.branch_agent", "BranchAgent"
        )

        with patch.object(branch_module.AgentS3, "__init__", fake_agent_s3_init):
            source = BranchAgent(
                worker_engine_params={"model": "fake"},
                grounding_agent_factory=FakeGroundingAgent,
                grounding_agent_factory_kwargs={"env": None, "nested": {"x": []}},
                platform="linux",
                max_trajectory_length=9,
                enable_reflection=True,
            )

            clone = source.clone()

        self.assertIsInstance(clone, BranchAgent)
        self.assertIsNot(clone, source)
        self.assertIsNot(clone.executor, source.executor)
        self.assertIsNot(clone.grounding_agent, source.grounding_agent)

        self.assertEqual(
            clone.executor.generator_agent.messages,
            source.executor.generator_agent.messages,
        )
        self.assertIsNot(
            clone.executor.generator_agent.messages,
            source.executor.generator_agent.messages,
        )
        self.assertEqual(
            clone.executor.generator_agent.system_prompt,
            source.executor.generator_agent.system_prompt,
        )
        self.assertEqual(
            clone.executor.reflection_agent.messages,
            source.executor.reflection_agent.messages,
        )
        self.assertIsNot(
            clone.executor.reflection_agent.messages,
            source.executor.reflection_agent.messages,
        )
        self.assertEqual(
            clone.executor.reflection_agent.system_prompt,
            source.executor.reflection_agent.system_prompt,
        )
        self.assertEqual(clone.executor.turn_count, source.executor.turn_count)
        self.assertEqual(clone.executor.worker_history, source.executor.worker_history)
        self.assertIsNot(clone.executor.worker_history, source.executor.worker_history)
        self.assertEqual(clone.executor.reflections, source.executor.reflections)
        self.assertIsNot(clone.executor.reflections, source.executor.reflections)
        self.assertEqual(
            clone.executor.screenshot_inputs, source.executor.screenshot_inputs
        )
        self.assertIsNot(
            clone.executor.screenshot_inputs, source.executor.screenshot_inputs
        )
        self.assertEqual(clone.executor.cost_this_turn, source.executor.cost_this_turn)
        self.assertEqual(
            clone.executor.max_trajectory_length, source.executor.max_trajectory_length
        )
        self.assertEqual(
            clone.executor.enable_reflection, source.executor.enable_reflection
        )
        self.assertEqual(clone.executor.temperature, source.executor.temperature)
        self.assertEqual(clone.executor.use_thinking, source.executor.use_thinking)

        self.assertEqual(clone.grounding_agent.notes, source.grounding_agent.notes)
        self.assertIsNot(clone.grounding_agent.notes, source.grounding_agent.notes)
        self.assertEqual(
            clone.grounding_agent.current_task_instruction,
            source.grounding_agent.current_task_instruction,
        )
        self.assertIsNot(
            clone.grounding_agent.current_task_instruction,
            source.grounding_agent.current_task_instruction,
        )
        self.assertIsNone(clone.grounding_agent.env)
        self.assertIsNone(clone.grounding_agent.obs)
        self.assertIsNone(clone.grounding_agent.last_code_agent_result)
        self.assertIsNone(clone.branch_id)

    def test_clone_isolation_failure_raises_runtime_error_not_assertion(self):
        branch_module = import_module(
            self, "gui_agents.s3_parallel.agents.branch_agent"
        )
        OriginalBranchAgent = import_attr(
            self, "gui_agents.s3_parallel.agents.branch_agent", "BranchAgent"
        )

        with patch.object(branch_module.AgentS3, "__init__", fake_agent_s3_init):
            source = OriginalBranchAgent(
                worker_engine_params={"model": "fake"},
                grounding_agent_factory=FakeGroundingAgent,
                grounding_agent_factory_kwargs={"env": None},
                platform="linux",
            )

            with patch.object(branch_module, "BranchAgent", return_value=source):
                with self.assertRaisesRegex(RuntimeError, "clone isolation"):
                    source.clone()

    def test_clone_uses_real_agent_s3_worker_construction_with_patched_lmm_factory(
        self,
    ):
        base_module = import_module(self, "gui_agents.s3.core.module")
        BranchAgent = import_attr(
            self, "gui_agents.s3_parallel.agents.branch_agent", "BranchAgent"
        )

        def create_fake_lmm_agent(_self, system_prompt=None, engine_params=None):
            agent = FakeLLMAgent("real-worker")
            agent.system_prompt = system_prompt or "default prompt"
            agent.messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": agent.system_prompt}],
                }
            ]
            return agent

        with patch.object(
            base_module.BaseModule, "_create_agent", create_fake_lmm_agent
        ):
            source = BranchAgent(
                worker_engine_params={"engine_type": "fake", "temperature": 0.37},
                grounding_agent_factory=MinimalGroundingAgent,
                grounding_agent_factory_kwargs={"env": None, "nested": {"x": []}},
                platform="linux",
                max_trajectory_length=6,
                enable_reflection=True,
            )

            source.executor.generator_agent.messages.append(
                {"role": "user", "content": [{"type": "text", "text": "source"}]}
            )
            source.executor.generator_agent.system_prompt = "source generator prompt"
            source.executor.reflection_agent.messages.append(
                {"role": "user", "content": [{"type": "text", "text": "reflect"}]}
            )
            source.executor.reflection_agent.system_prompt = "source reflection prompt"
            source.executor.turn_count = 3
            source.executor.worker_history = [{"plan": "source"}]
            source.executor.reflections = [{"reflection": "source"}]
            source.executor.screenshot_inputs = [b"screenshot"]
            source.executor.cost_this_turn = 2.5
            source.grounding_agent.notes = [{"note": "source"}]
            source.grounding_agent.current_task_instruction = {"task": "source"}
            source.grounding_agent.env = object()
            source.grounding_agent.obs = {"screenshot": b"old"}
            source.grounding_agent.last_code_agent_result = {"result": "old"}

            clone = source.clone()

        self.assertIsInstance(clone, BranchAgent)
        self.assertIsNot(clone.executor, source.executor)
        self.assertIsNot(clone.grounding_agent, source.grounding_agent)
        self.assertEqual(
            clone.executor.generator_agent.messages,
            source.executor.generator_agent.messages,
        )
        self.assertIsNot(
            clone.executor.generator_agent.messages,
            source.executor.generator_agent.messages,
        )
        self.assertEqual(
            clone.executor.generator_agent.system_prompt,
            "source generator prompt",
        )
        self.assertEqual(
            clone.executor.reflection_agent.messages,
            source.executor.reflection_agent.messages,
        )
        self.assertEqual(
            clone.executor.reflection_agent.system_prompt,
            "source reflection prompt",
        )
        self.assertEqual(clone.executor.turn_count, 3)
        self.assertEqual(clone.executor.worker_history, [{"plan": "source"}])
        self.assertIsNot(clone.executor.worker_history, source.executor.worker_history)
        self.assertEqual(clone.executor.reflections, [{"reflection": "source"}])
        self.assertIsNot(clone.executor.reflections, source.executor.reflections)
        self.assertEqual(clone.executor.screenshot_inputs, [b"screenshot"])
        self.assertIsNot(
            clone.executor.screenshot_inputs, source.executor.screenshot_inputs
        )
        self.assertEqual(clone.executor.cost_this_turn, 2.5)
        self.assertEqual(clone.executor.max_trajectory_length, 6)
        self.assertTrue(clone.executor.enable_reflection)
        self.assertEqual(clone.executor.temperature, 0.37)
        self.assertEqual(clone.grounding_agent.notes, [{"note": "source"}])
        self.assertIsNot(clone.grounding_agent.notes, source.grounding_agent.notes)
        self.assertEqual(
            clone.grounding_agent.current_task_instruction, {"task": "source"}
        )
        self.assertIsNone(clone.grounding_agent.env)
        self.assertIsNone(clone.grounding_agent.obs)
        self.assertIsNone(clone.grounding_agent.last_code_agent_result)


class ToTAgentSelectionTests(unittest.TestCase):
    def test_select_trajectory_builds_in_memory_multimodal_judge_request(self):
        tot_module = import_module(self, "gui_agents.s3_parallel.agents.tot_agent")
        ToTAgent = import_attr(
            self, "gui_agents.s3_parallel.agents.tot_agent", "ToTAgent"
        )
        Trajectory = import_attr(
            self, "gui_agents.s3_parallel.core.trajectory", "Trajectory"
        )
        TrajectoryStep = import_attr(
            self, "gui_agents.s3_parallel.core.trajectory", "TrajectoryStep"
        )

        fake_lmm_agent = Mock()
        fake_lmm_agent.messages = []
        fake_lmm_agent.reset = Mock()
        fake_lmm_agent.add_system_prompt = Mock()
        fake_lmm_agent.add_message = Mock()

        trajectories = [
            Trajectory(
                branch_id=1,
                initial_screenshot=b"initial-1",
                steps=[
                    TrajectoryStep(
                        turn_count=0,
                        screenshot=b"before-1",
                        action_code="pyautogui.click(1, 1)",
                        plan="click first",
                        reflection=None,
                    )
                ],
                final_screenshot=b"final-1",
                is_done=False,
                is_failed=False,
            ),
            Trajectory(
                branch_id=2,
                initial_screenshot=b"initial-2",
                steps=[
                    TrajectoryStep(
                        turn_count=0,
                        screenshot=b"before-2",
                        action_code="DONE",
                        plan="finished",
                        reflection="done",
                    )
                ],
                final_screenshot=b"final-2",
                is_done=True,
                is_failed=False,
            ),
        ]

        with patch.object(tot_module, "LMMAgent", return_value=fake_lmm_agent):
            with patch.object(
                tot_module, "call_llm_formatted", return_value="<answer>2</answer>"
            ) as call_llm:
                with patch.object(
                    tot_module, "split_thinking_response", return_value=("2", "")
                ) as split_response:
                    agent = ToTAgent(engine_params={"engine_type": "fake"})
                    selected = agent.select_trajectory("finish the task", trajectories)

        self.assertEqual(selected, 2)
        fake_lmm_agent.reset.assert_called_once()
        fake_lmm_agent.add_system_prompt.assert_called_once()
        system_prompt = fake_lmm_agent.add_system_prompt.call_args.args[0]
        self.assertIn("finish the task", system_prompt)
        self.assertIn("2", system_prompt)
        self.assertNotIn("<TASK_DESCRIPTION_INPUT>", system_prompt)
        self.assertNotIn("<NUMBER OF TRAJECTORIES>", system_prompt)

        self.assertEqual(fake_lmm_agent.add_message.call_count, 2)
        for call_args in fake_lmm_agent.add_message.call_args_list:
            self.assertEqual(call_args.kwargs["role"], "user")

        branch_messages = [
            call_args.kwargs.get("text_content") or call_args.args[0]
            for call_args in fake_lmm_agent.add_message.call_args_list
        ]
        image_payloads = [
            call_args.kwargs.get("image_content")
            for call_args in fake_lmm_agent.add_message.call_args_list
        ]
        self.assertTrue(any("pyautogui.click(1, 1)" in msg for msg in branch_messages))
        self.assertTrue(any("DONE" in msg for msg in branch_messages))
        self.assertTrue(any("click first" in msg for msg in branch_messages))
        self.assertTrue(any("finished" in msg for msg in branch_messages))
        self.assertIn(b"initial-1", image_payloads[0])
        self.assertIn(b"final-1", image_payloads[0])
        self.assertIn(b"initial-2", image_payloads[1])
        self.assertIn(b"final-2", image_payloads[1])
        call_llm.assert_called_once()
        split_response.assert_called_once_with("<answer>2</answer>")

    def test_select_trajectory_rejects_empty_trajectories(self):
        tot_module = import_module(self, "gui_agents.s3_parallel.agents.tot_agent")
        ToTAgent = import_attr(
            self, "gui_agents.s3_parallel.agents.tot_agent", "ToTAgent"
        )
        fake_lmm_agent = Mock()
        fake_lmm_agent.messages = []
        fake_lmm_agent.add_system_prompt = Mock()

        with patch.object(tot_module, "LMMAgent", return_value=fake_lmm_agent):
            agent = ToTAgent(engine_params={"engine_type": "fake"})
            with self.assertRaisesRegex(ValueError, "trajectories must not be empty"):
                agent.select_trajectory("finish the task", [])

        fake_lmm_agent.add_system_prompt.assert_not_called()

    def test_parse_selected_index_uses_split_thinking_response_answer_first(self):
        tot_module = import_module(self, "gui_agents.s3_parallel.agents.tot_agent")
        ToTAgent = import_attr(
            self, "gui_agents.s3_parallel.agents.tot_agent", "ToTAgent"
        )
        agent = ToTAgent.__new__(ToTAgent)

        with patch.object(
            tot_module, "split_thinking_response", return_value=("1", "2")
        ) as split_response:
            selected = agent._parse_selected_index("formatted response", 2)

        self.assertEqual(selected, 1)
        split_response.assert_called_once_with("formatted response")

    def test_parse_selected_index_returns_out_of_range_candidate_for_orchestrator(self):
        tot_module = import_module(self, "gui_agents.s3_parallel.agents.tot_agent")
        ToTAgent = import_attr(
            self, "gui_agents.s3_parallel.agents.tot_agent", "ToTAgent"
        )
        agent = ToTAgent.__new__(ToTAgent)

        with patch.object(
            tot_module, "split_thinking_response", return_value=("99", "")
        ):
            with self.assertLogs(
                "gui_agents.s3_parallel.agents.tot_agent", level="WARNING"
            ) as logs:
                selected = agent._parse_selected_index("formatted response", 2)

        self.assertEqual(selected, 99)
        self.assertTrue(any("out-of-range index 99" in line for line in logs.output))


class ParallelOrchestratorInitializationTests(unittest.TestCase):
    def test_parallel_orchestrator_initializes_tot_agent_and_stores_configuration(self):
        parallel_module = import_module(
            self, "gui_agents.s3_parallel.agents.parallel_orchestrator"
        )
        ParallelOrchestrator = import_attr(
            self,
            "gui_agents.s3_parallel.agents.parallel_orchestrator",
            "ParallelOrchestrator",
        )
        vm_interface = RecordingVMInterface()
        tot_agent = Mock(name="tot_agent")

        with patch.object(
            parallel_module, "ToTAgent", return_value=tot_agent
        ) as tot_agent_cls:
            orchestrator = ParallelOrchestrator(
                n_branches=3,
                depth=2,
                max_steps=5,
                tot_engine_params={"engine_type": "judge"},
                worker_engine_params={"engine_type": "worker"},
                grounding_agent_factory=MinimalGroundingAgent,
                grounding_agent_factory_kwargs={"env": None},
                platform="linux",
                max_trajectory_length=7,
                enable_reflection=False,
                vm_interface=vm_interface,
            )

        self.assertEqual(orchestrator.n_branches, 3)
        self.assertEqual(orchestrator.depth, 2)
        self.assertEqual(orchestrator.max_steps, 5)
        self.assertEqual(orchestrator.worker_engine_params, {"engine_type": "worker"})
        self.assertIs(orchestrator.grounding_agent_factory, MinimalGroundingAgent)
        self.assertEqual(orchestrator.grounding_agent_factory_kwargs, {"env": None})
        self.assertEqual(orchestrator.platform, "linux")
        self.assertEqual(orchestrator.max_trajectory_length, 7)
        self.assertFalse(orchestrator.enable_reflection)
        self.assertIs(orchestrator.vm_interface, vm_interface)
        self.assertIs(orchestrator.tot_agent, tot_agent)

        tot_args, tot_kwargs = tot_agent_cls.call_args
        self.assertIn({"engine_type": "judge"}, [*tot_args, *tot_kwargs.values()])


class ParallelOrchestratorRunTests(unittest.TestCase):
    def make_orchestrator(
        self,
        *,
        n_branches=3,
        depth=2,
        max_steps=5,
        selector=None,
        vm_interface=None,
    ):
        parallel_module = import_module(
            self, "gui_agents.s3_parallel.agents.parallel_orchestrator"
        )
        ParallelOrchestrator = import_attr(
            self,
            "gui_agents.s3_parallel.agents.parallel_orchestrator",
            "ParallelOrchestrator",
        )
        selector = selector or Mock(name="selector")
        vm_interface = vm_interface or RecordingVMInterface()
        CloneableBranch.next_id = 0

        branch_patch = patch.object(parallel_module, "BranchAgent", CloneableBranch)
        selector_patch = patch.object(
            parallel_module, "ToTAgent", return_value=selector
        )
        branch_patch.start()
        selector_patch.start()
        self.addCleanup(branch_patch.stop)
        self.addCleanup(selector_patch.stop)

        orchestrator = ParallelOrchestrator(
            n_branches=n_branches,
            depth=depth,
            max_steps=max_steps,
            tot_engine_params={"engine_type": "judge"},
            worker_engine_params={"engine_type": "worker"},
            grounding_agent_factory=MinimalGroundingAgent,
            grounding_agent_factory_kwargs={"env": None},
            platform="linux",
            vm_interface=vm_interface,
        )
        return orchestrator, selector, vm_interface

    def make_trajectory(
        self,
        *,
        branch_id,
        round_depth,
        is_done=False,
        is_failed=False,
        action_code=None,
    ):
        Trajectory = import_attr(
            self, "gui_agents.s3_parallel.core.trajectory", "Trajectory"
        )
        TrajectoryStep = import_attr(
            self, "gui_agents.s3_parallel.core.trajectory", "TrajectoryStep"
        )
        action_code = action_code or f"action-{branch_id}"
        return Trajectory(
            branch_id=branch_id,
            initial_screenshot=f"initial-{branch_id}".encode(),
            steps=[
                TrajectoryStep(
                    turn_count=turn,
                    screenshot=f"before-{branch_id}-{turn}".encode(),
                    action_code=action_code,
                    plan=f"plan-{branch_id}-{turn}",
                    reflection=None,
                )
                for turn in range(round_depth)
            ],
            final_screenshot=f"final-{branch_id}".encode(),
            is_done=is_done,
            is_failed=is_failed,
        )

    def test_run_executes_expected_round_count_until_step_budget_exhausted(self):
        selector = Mock(name="selector")
        selector.select_trajectory.return_value = 1
        orchestrator, selector, vm_interface = self.make_orchestrator(
            n_branches=3,
            depth=2,
            max_steps=5,
            selector=selector,
        )
        run_calls = []
        test_case = self

        def fake_run_branch(
            _orchestrator, branch, handle, instruction, branch_id, round_depth
        ):
            run_calls.append(
                {
                    "branch": branch,
                    "handle": handle,
                    "instruction": instruction,
                    "branch_id": branch_id,
                    "round_depth": round_depth,
                }
            )
            return test_case.make_trajectory(
                branch_id=branch_id,
                round_depth=round_depth,
            )

        with patch.object(
            type(orchestrator), "_run_branch_terminal_aware", fake_run_branch
        ):
            final_trajectory = orchestrator.run("complete the task")

        self.assertEqual(len(run_calls), 9)
        self.assertEqual(selector.select_trajectory.call_count, 3)
        self.assertEqual(vm_interface.spawn_calls, [1])
        self.assertEqual(
            [count for _handle, count in vm_interface.clone_calls], [2, 2, 2]
        )
        self.assertTrue(all(isinstance(call["handle"], VMHandle) for call in run_calls))
        self.assertEqual(
            sorted(call["round_depth"] for call in run_calls),
            [1, 1, 1, 2, 2, 2, 2, 2, 2],
        )
        self.assertEqual(
            sorted(call["branch_id"] for call in run_calls),
            [0, 0, 0, 1, 1, 1, 2, 2, 2],
        )
        self.assertTrue(
            all(call["instruction"] == "complete the task" for call in run_calls)
        )
        self.assertEqual(final_trajectory.branch_id, 0)
        self.assertEqual(len(vm_interface.shutdown_calls), 4)
        self.assertEqual(len(vm_interface.shutdown_calls[-1]), 1)

    def test_run_rejects_invalid_configuration_with_value_error(self):
        for kwargs, message in [
            ({"n_branches": 0}, "n_branches"),
            ({"depth": 0}, "depth"),
            ({"max_steps": 0}, "max_steps"),
        ]:
            with self.subTest(kwargs=kwargs):
                orchestrator, _selector, _vm_interface = self.make_orchestrator(
                    **kwargs
                )
                with self.assertRaisesRegex(ValueError, message):
                    orchestrator.run("complete the task")

    def test_run_raises_clear_error_when_selection_returns_no_winner(self):
        orchestrator, _selector, vm_interface = self.make_orchestrator(
            n_branches=1,
            depth=1,
            max_steps=1,
        )

        with patch.object(
            type(orchestrator),
            "_run_branch_terminal_aware",
            return_value=self.make_trajectory(branch_id=0, round_depth=1),
        ):
            with patch.object(
                orchestrator, "_select_winner_with_retry", return_value=None
            ):
                with self.assertRaisesRegex(RuntimeError, "failed to select"):
                    orchestrator.run("complete the task")

        self.assertEqual(vm_interface.shutdown_calls, [[VMHandle("vm-0")]])

    def test_run_converts_round_timeout_to_failed_trajectories(self):
        parallel_module = import_module(
            self, "gui_agents.s3_parallel.agents.parallel_orchestrator"
        )
        selector = Mock(name="selector")
        selector.select_trajectory.return_value = 1
        orchestrator, selector, _vm_interface = self.make_orchestrator(
            n_branches=2,
            depth=1,
            max_steps=1,
            selector=selector,
        )

        class PendingFuture:
            def __init__(self):
                self.cancelled = False

            def done(self):
                return False

            def cancel(self):
                self.cancelled = True
                return True

        class FakePool:
            instances = []

            def __init__(self, max_workers):
                self.max_workers = max_workers
                self.futures = []
                self.shutdown_kwargs = None
                FakePool.instances.append(self)

            def submit(self, *args, **kwargs):
                future = PendingFuture()
                self.futures.append(future)
                return future

            def shutdown(self, **kwargs):
                self.shutdown_kwargs = kwargs

        with self.assertLogs(
            "gui_agents.s3_parallel.agents.parallel_orchestrator", level="WARNING"
        ) as logs:
            with patch.object(parallel_module, "ThreadPoolExecutor", FakePool):
                with patch.object(
                    parallel_module, "as_completed", side_effect=FuturesTimeoutError
                ):
                    final_trajectory = orchestrator.run("complete the task")

        self.assertTrue(final_trajectory.is_failed)
        self.assertEqual(
            final_trajectory.steps[0].action_code, "# branch_exception: TimeoutError"
        )
        self.assertTrue(any("branch rollout timed out" in line for line in logs.output))
        self.assertTrue(
            all(future.cancelled for future in FakePool.instances[0].futures)
        )
        self.assertEqual(
            FakePool.instances[0].shutdown_kwargs,
            {"wait": False, "cancel_futures": True},
        )
        selector.select_trajectory.assert_called_once()

    def test_run_with_one_branch_does_not_clone_and_selects_single_trajectory(self):
        selected_batches = []

        def select_only_branch(instruction, trajectories):
            selected_batches.append(trajectories)
            return 1

        selector = Mock(name="selector")
        selector.select_trajectory.side_effect = select_only_branch
        orchestrator, selector, vm_interface = self.make_orchestrator(
            n_branches=1,
            depth=2,
            max_steps=3,
            selector=selector,
        )
        run_calls = []
        test_case = self

        def fake_run_branch(
            _orchestrator, branch, handle, instruction, branch_id, round_depth
        ):
            run_calls.append(
                {
                    "branch": branch,
                    "handle": handle,
                    "instruction": instruction,
                    "branch_id": branch_id,
                    "round_depth": round_depth,
                }
            )
            return test_case.make_trajectory(
                branch_id=branch_id,
                round_depth=round_depth,
            )

        with patch.object(
            type(orchestrator), "_run_branch_terminal_aware", fake_run_branch
        ):
            final_trajectory = orchestrator.run("complete the task")

        self.assertEqual(vm_interface.spawn_calls, [1])
        self.assertEqual(vm_interface.clone_calls, [])
        self.assertEqual(selector.select_trajectory.call_count, 2)
        self.assertEqual(len(selected_batches), 2)
        for trajectories in selected_batches:
            self.assertEqual([trajectory.branch_id for trajectory in trajectories], [0])
        self.assertEqual(
            [(call["branch_id"], call["round_depth"]) for call in run_calls],
            [(0, 2), (0, 1)],
        )
        self.assertTrue(all(isinstance(call["handle"], VMHandle) for call in run_calls))
        self.assertEqual(final_trajectory.branch_id, 0)
        self.assertEqual(vm_interface.shutdown_calls, [[VMHandle("vm-0")]])

    def test_run_waits_for_all_branches_before_selector_and_only_selected_terminal_stops(
        self,
    ):
        selected_batches = []

        def select_branch_one(instruction, trajectories):
            selected_batches.append(trajectories)
            return 2

        selector = Mock(name="selector")
        selector.select_trajectory.side_effect = select_branch_one
        orchestrator, selector, _vm_interface = self.make_orchestrator(
            n_branches=3,
            depth=2,
            max_steps=4,
            selector=selector,
        )
        run_calls = []
        test_case = self

        def fake_run_branch(
            _orchestrator, branch, handle, instruction, branch_id, round_depth
        ):
            run_calls.append(branch_id)
            if branch_id == 0:
                return test_case.make_trajectory(
                    branch_id=branch_id,
                    round_depth=round_depth,
                    is_done=True,
                    action_code="DONE",
                )
            return test_case.make_trajectory(
                branch_id=branch_id,
                round_depth=round_depth,
            )

        with patch.object(
            type(orchestrator), "_run_branch_terminal_aware", fake_run_branch
        ):
            final_trajectory = orchestrator.run("complete the task")

        self.assertEqual(selector.select_trajectory.call_count, 2)
        self.assertEqual(len(run_calls), 6)
        self.assertEqual(len(selected_batches), 2)
        for trajectories in selected_batches:
            self.assertEqual(
                [trajectory.branch_id for trajectory in trajectories], [0, 1, 2]
            )
            self.assertTrue(trajectories[0].is_done)
            self.assertEqual(trajectories[0].steps[0].action_code, "DONE")
            self.assertFalse(trajectories[1].is_done)
            self.assertFalse(trajectories[1].is_failed)
            self.assertFalse(trajectories[2].is_done)
            self.assertFalse(trajectories[2].is_failed)

        self.assertEqual(final_trajectory.branch_id, 1)
        self.assertFalse(final_trajectory.is_done)
        self.assertFalse(final_trajectory.is_failed)


class ParallelOrchestratorHelperTests(unittest.TestCase):
    def make_orchestrator_without_init(self):
        ParallelOrchestrator = import_attr(
            self,
            "gui_agents.s3_parallel.agents.parallel_orchestrator",
            "ParallelOrchestrator",
        )
        return ParallelOrchestrator.__new__(ParallelOrchestrator)

    def test_action_shape_terminal_and_selector_normalization_helpers(self):
        orchestrator = self.make_orchestrator_without_init()

        self.assertEqual(orchestrator._extract_single_action(["DONE"]), "DONE")
        for bad_actions in ["DONE", [], ["a", "b"], [123]]:
            with self.subTest(bad_actions=bad_actions):
                with self.assertRaises(ValueError):
                    orchestrator._extract_single_action(bad_actions)

        self.assertEqual(orchestrator._parse_terminal_action(" DONE \n"), "done")
        self.assertEqual(orchestrator._parse_terminal_action("fail"), "fail")
        self.assertIsNone(orchestrator._parse_terminal_action("DONE()"))
        self.assertIsNone(
            orchestrator._parse_terminal_action("pyautogui.write('DONE')")
        )

        self.assertIsNone(orchestrator._normalize_selector_output(0, 3))
        self.assertEqual(orchestrator._normalize_selector_output(1, 3), 0)
        self.assertEqual(orchestrator._normalize_selector_output(2, 3), 1)
        self.assertEqual(orchestrator._normalize_selector_output(3, 3), 2)
        self.assertIsNone(orchestrator._normalize_selector_output("1", 3))
        self.assertIsNone(orchestrator._normalize_selector_output(4, 3))
        self.assertIsNone(orchestrator._normalize_selector_output(-1, 3))

    def test_select_winner_retries_invalid_outputs_then_returns_valid_index(self):
        orchestrator = self.make_orchestrator_without_init()
        orchestrator.tot_agent = Mock()
        orchestrator.tot_agent.select_trajectory.side_effect = [
            RuntimeError("parser broke"),
            2,
            2,
        ]

        with self.assertLogs(
            "gui_agents.s3_parallel.agents.parallel_orchestrator", level="WARNING"
        ) as logs:
            selected = orchestrator._select_winner_with_retry(
                "task", ["traj-0", "traj-1", "traj-2"], max_retries=2
            )

        self.assertEqual(selected, 1)
        self.assertEqual(orchestrator.tot_agent.select_trajectory.call_count, 2)
        self.assertTrue(any("selector attempt failed" in line for line in logs.output))

    def test_select_winner_falls_back_to_random_valid_index(self):
        orchestrator = self.make_orchestrator_without_init()
        orchestrator.tot_agent = Mock()
        orchestrator.tot_agent.select_trajectory.return_value = 99

        with self.assertLogs(
            "gui_agents.s3_parallel.agents.parallel_orchestrator", level="WARNING"
        ) as logs:
            with patch.object(random, "choice", return_value=1) as random_choice:
                selected = orchestrator._select_winner_with_retry(
                    "task", ["traj-0", "traj-1"], max_retries=1
                )

        self.assertEqual(selected, 1)
        random_choice.assert_called_once_with([0, 1])
        self.assertEqual(orchestrator.tot_agent.select_trajectory.call_count, 2)
        self.assertTrue(any("falling back to random" in line for line in logs.output))

    def test_bind_vm_to_agent_sets_fresh_env_observation_and_branch_id(self):
        bind_vm_to_agent = import_attr(
            self,
            "gui_agents.s3_parallel.agents.parallel_orchestrator",
            "bind_vm_to_agent",
        )

        handle = object()
        env = object()
        obs = {"screenshot": b"screen"}
        vm_interface = Mock()
        vm_interface.make_branch_env.return_value = env
        vm_interface.get_observation.return_value = obs
        branch = Mock()
        branch.grounding_agent.env = object()
        branch.grounding_agent.obs = {"old": True}
        branch.grounding_agent.last_code_agent_result = {"old": True}

        bind_vm_to_agent(vm_interface, branch, handle, branch_id=5)

        vm_interface.make_branch_env.assert_called_once_with(handle)
        vm_interface.get_observation.assert_called_once_with(handle)
        self.assertIs(branch.grounding_agent.env, env)
        self.assertEqual(branch.grounding_agent.obs, obs)
        self.assertIsNone(branch.grounding_agent.last_code_agent_result)
        self.assertEqual(branch.branch_id, 5)

    def test_terminal_branch_executes_terminal_action_once_then_noops(self):
        orchestrator = self.make_orchestrator_without_init()

        class FakeVM:
            def __init__(self):
                self.observations = [{"screenshot": b"initial"}]
                self.step_calls = []

            def get_observation(self, handle):
                return self.observations[-1]

            def step(self, handle, action_code):
                self.step_calls.append((handle, action_code))
                next_obs = {"screenshot": f"after-{len(self.step_calls)}".encode()}
                self.observations.append(next_obs)
                return next_obs, 0.0, False, {}

        class DoneBranch:
            def __init__(self):
                self.predict_calls = []

            def predict(self, instruction, observation):
                self.predict_calls.append((instruction, observation))
                return {"plan": "declare done", "reflection": None}, ["DONE"]

        vm = FakeVM()
        branch = DoneBranch()
        handle = object()
        orchestrator.vm_interface = vm

        trajectory = orchestrator._run_branch_terminal_aware(
            branch=branch,
            handle=handle,
            instruction="finish",
            branch_id=3,
            round_depth=3,
        )

        self.assertTrue(trajectory.is_done)
        self.assertFalse(trajectory.is_failed)
        self.assertEqual(trajectory.branch_id, 3)
        self.assertEqual(trajectory.initial_screenshot, b"initial")
        self.assertEqual(trajectory.final_screenshot, b"after-1")
        self.assertEqual(
            branch.predict_calls,
            [("finish", {"screenshot": b"initial"})],
        )
        self.assertEqual(vm.step_calls, [(handle, "DONE")])
        self.assertEqual(trajectory.steps[0].screenshot, b"initial")
        self.assertEqual(trajectory.steps[0].plan, "declare done")
        self.assertIsNone(trajectory.steps[0].reflection)
        self.assertEqual(
            [step.action_code for step in trajectory.steps],
            ["DONE", "# terminal_noop", "# terminal_noop"],
        )

    def test_branch_grounding_observation_tracks_each_turn(self):
        orchestrator = self.make_orchestrator_without_init()

        class ObsVM:
            def __init__(self):
                self.current_obs = {"screenshot": b"initial"}

            def get_observation(self, handle):
                return self.current_obs

            def step(self, handle, action_code):
                if action_code == "first":
                    self.current_obs = {"screenshot": b"second"}
                else:
                    self.current_obs = {"screenshot": b"third"}
                return self.current_obs, 0.0, False, {}

        class ObsReadingBranch:
            def __init__(self):
                self.grounding_agent = Mock()
                self.grounding_agent.obs = {"screenshot": b"stale"}
                self.seen = []

            def predict(self, instruction, observation):
                self.seen.append((observation, self.grounding_agent.obs))
                action = "first" if len(self.seen) == 1 else "second"
                return {"plan": action, "reflection": None}, [action]

        vm = ObsVM()
        branch = ObsReadingBranch()
        orchestrator.vm_interface = vm

        trajectory = orchestrator._run_branch_terminal_aware(
            branch=branch,
            handle=object(),
            instruction="continue",
            branch_id=0,
            round_depth=2,
        )

        self.assertEqual(
            branch.seen,
            [
                ({"screenshot": b"initial"}, {"screenshot": b"initial"}),
                ({"screenshot": b"second"}, {"screenshot": b"second"}),
            ],
        )
        self.assertEqual(branch.grounding_agent.obs, {"screenshot": b"third"})
        self.assertEqual(trajectory.final_screenshot, b"third")

    def test_env_done_from_vm_step_does_not_mark_trajectory_terminal(self):
        orchestrator = self.make_orchestrator_without_init()

        class EnvDoneVM:
            def __init__(self):
                self.current_obs = {"screenshot": b"initial"}

            def get_observation(self, handle):
                return self.current_obs

            def step(self, handle, action_code):
                self.current_obs = {"screenshot": b"next"}
                return self.current_obs, 0.0, True, {}

        class NonTerminalBranch:
            def __init__(self):
                self.count = 0

            def predict(self, instruction, observation):
                self.count += 1
                return {"plan": f"step {self.count}", "reflection": None}, [
                    f"pyautogui.click({self.count}, {self.count})"
                ]

        vm = EnvDoneVM()
        branch = NonTerminalBranch()
        orchestrator.vm_interface = vm

        trajectory = orchestrator._run_branch_terminal_aware(
            branch=branch,
            handle=object(),
            instruction="continue",
            branch_id=0,
            round_depth=2,
        )

        self.assertFalse(trajectory.is_done)
        self.assertFalse(trajectory.is_failed)
        self.assertEqual(branch.count, 2)
        self.assertEqual(len(trajectory.steps), 2)
