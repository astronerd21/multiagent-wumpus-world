import os
import re
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import main
from src.environment.models import Action, Direction
from src.communication.message_bus import MessageType


def episode(**changes):
    result = {
        "alive": True,
        "escaped": True,
        "gold_count": 0,
        "target_gold": 2,
        "steps": 5,
        "max_steps": 10,
        "score": 0,
        "num_agents": 1,
        "message_count": 0,
    }
    result.update(changes)
    result.setdefault("gold_collected", result["gold_count"])
    result.setdefault("gold_returned", result["gold_count"] if result["escaped"] else 0)
    result.setdefault("total_actions", result["steps"])
    result.setdefault("dead_agents", 0 if result["alive"] else result["num_agents"])
    timed_out = (
        result["alive"]
        and not result["escaped"]
        and result["steps"] >= result["max_steps"]
    )
    result.setdefault("timed_out_agents", result["num_agents"] if timed_out else 0)
    return result


class BenchmarkTests(unittest.TestCase):
    def report(self, results, mode: str = "single", variant: str = "none"):
        with patch.object(main, "run_episode", side_effect=results):
            return main.format_benchmark(len(results), mode=mode, variant=variant)

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return subprocess.run(
            [sys.executable, "main.py", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_each_outcome_independently(self):
        cases = {
            "Full Wins": episode(gold_count=2),
            "Partial Wins": episode(gold_count=1),
            "Safe Retreats": episode(),
            "Deaths": episode(alive=False, escaped=False),
            "Timeouts": episode(escaped=False, steps=10),
        }
        for expected, result in cases.items():
            with self.subTest(outcome=expected):
                report = self.report([result])
                for name in cases:
                    count = 1 if name == expected else 0
                    self.assertRegex(report, rf"{re.escape(name)}:\s+{count}\s+\(")

    def test_outcomes_are_exclusive_and_exhaustive(self):
        results = [
            episode(gold_count=2),
            episode(gold_count=1),
            episode(),
            episode(alive=False, escaped=False),
            episode(escaped=False, steps=10),
        ]
        report = self.report(results)
        counts = dict(
            re.findall(
                r"^  (Full Wins|Partial Wins|Safe Retreats|Deaths|Timeouts):\s+(\d+)",
                report,
                re.MULTILINE,
            )
        )
        self.assertEqual(
            {name: int(value) for name, value in counts.items()},
            {
                "Full Wins": 1,
                "Partial Wins": 1,
                "Safe Retreats": 1,
                "Deaths": 1,
                "Timeouts": 1,
            },
        )
        self.assertEqual(sum(map(int, counts.values())), len(results))

    def test_zero_target_is_full_win(self):
        report = self.report([episode(target_gold=0)])
        self.assertRegex(report, r"Full Wins:\s+1\s+\(100\.0%\)")
        self.assertRegex(report, r"Safe Retreats:\s+0\s+\(0\.0%\)")
        self.assertRegex(report, r"Gold Collected:\s+0/0\s+\(0\.0%\)")
        self.assertRegex(report, r"Gold Returned:\s+0/0\s+\(0\.0%\)")

    def test_report_lines_are_right_aligned(self):
        report = self.report([episode(gold_count=2, score=1950, steps=12)])
        metric_lines = report.splitlines()[1:]
        self.assertEqual(len({len(line) for line in metric_lines}), 1)

    def test_gold_count_exceeds_target_is_rejected(self):
        invalid_result = episode(gold_count=3, target_gold=2)

        with self.assertRaisesRegex(ValueError, "gold_count cannot exceed target_gold"):
            self.report([invalid_result])

    def test_death_and_escape_on_limit_take_precedence_over_timeout(self):
        report = self.report(
            [
                episode(alive=False, escaped=False, steps=10),
                episode(gold_count=2, steps=10),
            ]
        )
        self.assertRegex(report, r"Deaths:\s+1\s+\(50\.0%\)")
        self.assertRegex(report, r"Full Wins:\s+1\s+\(50\.0%\)")
        self.assertRegex(report, r"Timeouts:\s+0\s+\(0\.0%\)")

    def test_nonpositive_episodes_are_rejected(self):
        for count in (0, -1):
            for mode in ("single", "multi"):
                with self.subTest(count=count, mode=mode):
                    with self.assertRaisesRegex(ValueError, "greater than zero"):
                        main.format_benchmark(count, mode)

    def test_unfinished_episode_is_not_a_timeout(self):
        with self.assertRaisesRegex(ValueError, "without escape, death, or timeout"):
            self.report([episode(escaped=False, steps=9)])

    def test_episode_retains_actual_initial_gold_after_collection(self):
        # Five requested pieces are capped by the two available cells.
        config = {
            "width": 3,
            "height": 1,
            "pit_prob": 0,
            "num_wumpuses": 0,
            "num_gold": 5,
            "wumpus_hp": 1,
            "allow_arrow_resupply": False,
        }
        with patch.object(main, "SINGLE_WORLD_CONFIG", config):
            result = main.run_episode(seed=42, verbose=False)
        self.assertEqual(result["target_gold"], 2)
        self.assertEqual(result["gold_count"], 2)
        self.assertEqual(result["gold_collected"], 2)
        self.assertEqual(result["gold_returned"], 2)
        self.assertTrue(result["escaped"])
        self.assertEqual(result["score"], 2000 - result["steps"])
        self.assertEqual(result["max_steps"], 30)
        self.assertEqual(result["num_agents"], 1)
        self.assertEqual(result["dead_agents"], 0)
        self.assertEqual(result["timed_out_agents"], 0)
        self.assertEqual(result["total_actions"], result["steps"])
        self.assertEqual(result["message_count"], 0)

    def test_single_mode_world_rules(self):
        world, agents, _ = main._setup_world_and_agents(seed=42, mode="single")
        self.assertEqual(world.wumpus_hp, 1)
        self.assertFalse(world.allow_arrow_resupply)
        self.assertEqual(len(agents), 1)

    def test_variant_validation(self):
        with self.assertRaisesRegex(ValueError, "Unknown variant"):
            main.run_episode(seed=42, verbose=False, mode="multi", variant="invalid")
        with self.assertRaisesRegex(ValueError, "Unknown variant"):
            main.format_benchmark(1, mode="single", variant="invalid")

        for variant in ("comm", "cnp", "planning"):
            with self.subTest(mode="single", variant=variant):
                with self.assertRaisesRegex(ValueError, "only supported in multi"):
                    main.run_episode(
                        seed=42, verbose=False, mode="single", variant=variant
                    )

        for variant in ("planning",):
            with self.subTest(mode="multi", variant=variant):
                with self.assertRaises(NotImplementedError):
                    main.run_episode(
                        seed=42, verbose=False, mode="multi", variant=variant
                    )

        for variant in ("comm", "cnp"):
            with self.subTest(implemented=variant):
                result = main.run_episode(
                    seed=42, verbose=False, mode="multi", variant=variant
                )
                self.assertEqual(result["variant"], variant)

    def test_total_actions_excludes_noop(self):
        class StubNoOpAgent:

            def __init__(self, agent_id, *args, **kwargs):
                self.agent_id = agent_id
                self._calls = 0

            def perceive(self, percept) -> None:
                pass

            def choose_action(self) -> Action:
                self._calls += 1
                return Action.NO_OP if self._calls == 1 else Action.CLIMB

        with patch.object(main, "LogicalSingleAgent", StubNoOpAgent):
            result = main.run_episode(seed=1, verbose=False, mode="single")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["total_actions"], 1)

    def test_cli_validation(self):
        for bad_count in ("0", "-5"):
            with self.subTest(benchmark=bad_count):
                proc = self._run_cli("--benchmark", bad_count)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("--benchmark must be greater than zero", proc.stderr)

        proc_single_comm = self._run_cli("--mode", "single", "--variant", "comm")
        self.assertNotEqual(proc_single_comm.returncode, 0)
        self.assertIn("only supported in multi-agent mode", proc_single_comm.stderr)

        proc_unknown = self._run_cli("--mode", "multi", "--variant", "bogus")
        self.assertNotEqual(proc_unknown.returncode, 0)
        self.assertIn("invalid choice", proc_unknown.stderr)

        for variant in ("comm", "cnp"):
            proc_ok = self._run_cli(
                "--benchmark", "1", "--mode", "multi", "--variant", variant
            )
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
        proc = self._run_cli("--mode", "multi", "--variant", "planning")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("not implemented yet", proc.stderr)


class CommunicationIntegrationTests(unittest.TestCase):
    CONFIG = {
        "width": 3,
        "height": 2,
        "pit_prob": 0,
        "num_wumpuses": 0,
        "num_gold": 1,
        "wumpus_hp": 2,
        "allow_arrow_resupply": True,
    }
    SPECS = [
        ("a", Direction.EAST, Direction.EAST, "1", "blue"),
        ("b", Direction.NORTH, Direction.NORTH, "2", "green"),
        ("c", Direction.NORTH, Direction.NORTH, "3", "red"),
    ]

    def initialize(self):
        with patch.object(main, "MULTI_WORLD_CONFIG", self.CONFIG), patch.object(
            main, "MULTI_AGENT_SPECS", self.SPECS
        ):
            return main._initialize_simulation(42, "multi", "comm")

    def test_real_episodes_and_message_counts(self):
        comm = main.run_episode(seed=42, verbose=False, mode="multi", variant="comm")
        self.assertGreater(comm["message_count"], 0)
        self.assertLessEqual(comm["steps"], comm["max_steps"])
        for mode in ("single", "multi"):
            with self.subTest(mode=mode):
                result = main.run_episode(
                    seed=42, verbose=False, mode=mode, variant="none"
                )
                self.assertEqual(result["message_count"], 0)

    def test_cnp_episode_and_message_count(self):
        cnp = main.run_episode(seed=42, verbose=False, mode="multi", variant="cnp")
        self.assertEqual(cnp["variant"], "cnp")
        self.assertGreater(cnp["message_count"], 0)
        self.assertLessEqual(cnp["steps"], cnp["max_steps"])

    def test_initial_and_post_step_messages_arrive_next_step(self):
        world, agents, _, bus = self.initialize()
        self.assertEqual(bus.message_count, 3)
        self.assertTrue(all(not agent.team_visited for agent in agents.values()))
        with patch.object(
            agents["a"], "receive_messages", wraps=agents["a"].receive_messages
        ) as received:
            main._simulation_step(world, agents, bus)
            first = received.call_args.args[0]
            self.assertTrue(first)
            self.assertTrue(all(msg.step == 0 for msg in first))
            self.assertIn((0, 0), agents["a"].team_visited)
            self.assertTrue(any(msg.step == 1 for msg in bus.messages))
            self.assertFalse(any(msg.step == 1 for msg in first))
            main._simulation_step(world, agents, bus)
            second = received.call_args.args[0]
            self.assertTrue(any(msg.step == 1 for msg in second))

    def test_death_broadcast_once_with_final_position_and_next_step_timestamp(self):
        world, agents, _, bus = self.initialize()
        world.pits = {(1, 0)}
        with patch.object(
            agents["a"], "choose_action", return_value=Action.MOVE_FORWARD
        ), patch.object(
            agents["b"], "choose_action", return_value=Action.MOVE_FORWARD
        ), patch.object(
            agents["c"], "choose_action", return_value=Action.NO_OP
        ):
            world.agents["b"].direction = Direction.EAST
            main._simulation_step(world, agents, bus)
            deaths = [m for m in bus.messages if m.msg_type == MessageType.AGENT_DEAD]
            self.assertEqual({m.sender_id for m in deaths}, {"a", "b"})
            self.assertEqual(len(deaths), 2)
            self.assertTrue(all(m.payload == {"pos": (1, 0)} for m in deaths))
            self.assertTrue(all(m.step == world.step_count - 1 for m in deaths))
            # deliver() with the same timestamp must retain the messages.
            self.assertFalse(
                any(
                    m.msg_type == MessageType.AGENT_DEAD
                    for m in bus.deliver(world.agents, step=0)["c"]
                )
            )
            with patch.object(
                agents["c"], "receive_messages", wraps=agents["c"].receive_messages
            ) as received:
                main._simulation_step(world, agents, bus)
                delivered = received.call_args.args[0]
                self.assertEqual(
                    sum(m.msg_type == MessageType.AGENT_DEAD for m in delivered), 2
                )
                main._simulation_step(world, agents, bus)
                self.assertFalse(
                    any(
                        m.msg_type == MessageType.AGENT_DEAD
                        for m in received.call_args.args[0]
                    )
                )
            self.assertFalse(
                any(m.msg_type == MessageType.AGENT_DEAD for m in bus.messages)
            )

    def test_fresh_bus_per_simulation_and_absent_for_none(self):
        world, agents, _, first = self.initialize()
        main._simulation_step(world, agents, first)
        _, _, _, second = self.initialize()
        self.assertIsNot(first, second)
        self.assertEqual(second.message_count, 3)
        self.assertTrue(all(m.step == 0 for m in second.messages))
        for mode in ("single", "multi"):
            with self.subTest(mode=mode):
                _, _, _, bus = main._initialize_simulation(42, mode, "none")
                self.assertIsNone(bus)

    def test_initial_and_each_post_step_percept_processed_once(self):
        calls = []
        original = main.LogicalMultiAgent.perceive

        def record(agent, percept):
            calls.append(agent.agent_id)
            return original(agent, percept)

        with patch.object(main.LogicalMultiAgent, "perceive", record):
            world, agents, _, bus = self.initialize()
            self.assertEqual(sorted(calls), ["a", "b", "c"])
            calls.clear()
            with patch.object(
                agents["a"], "choose_action", return_value=Action.NO_OP
            ), patch.object(
                agents["b"], "choose_action", return_value=Action.NO_OP
            ), patch.object(
                agents["c"], "choose_action", return_value=Action.NO_OP
            ):
                main._simulation_step(world, agents, bus)
                self.assertEqual(sorted(calls), ["a", "b", "c"])

    def test_gui_switch_and_reset_create_fresh_buses_and_share_step(self):
        callbacks = {}
        created = []
        steps = []
        original_init = main._initialize_simulation
        original_step = main._simulation_step

        def initialize(*args, **kwargs):
            result = original_init(*args, **kwargs)
            created.append(result)
            return result

        def step(world, agents, bus):
            steps.append((world, bus))
            return original_step(world, agents, bus)

        class FakeRoot:
            def mainloop(self):
                callbacks["on_start_mode"]("multi", "comm")
                callbacks["on_step"]()
                callbacks["on_reset"]()
                callbacks["on_step"]()
                callbacks["on_start_mode"]("multi", "none")
                callbacks["on_step"]()
                callbacks["on_start_mode"]("multi", "comm")

        def app(_root, **kwargs):
            callbacks.update(kwargs)

        fake_ctk = types.ModuleType("customtkinter")
        fake_ctk.CTk = FakeRoot
        fake_app = types.ModuleType("src.gui.app")
        fake_app.WumpusWorldApp = app
        with patch.dict(
            sys.modules, {"customtkinter": fake_ctk, "src.gui.app": fake_app}
        ), patch.object(
            main, "_initialize_simulation", side_effect=initialize
        ), patch.object(
            main, "_simulation_step", side_effect=step
        ):
            main.start_gui(seed=42, initial_variant="comm")
        buses = [entry[3] for entry in created]
        self.assertIsNone(buses[0])  # initial single-agent simulation
        self.assertTrue(all(buses[i] is not None for i in (1, 2, 4)))
        self.assertEqual(len({id(buses[i]) for i in (1, 2, 4)}), 3)
        self.assertIsNone(buses[3])
        self.assertEqual([bus for _, bus in steps], [buses[1], buses[2], None])
        self.assertEqual(
            [world for world, _ in steps], [created[i][0] for i in (1, 2, 3)]
        )


class MultiAgentBenchmarkTests(unittest.TestCase):
    def test_multi_mode_outcomes_and_aggregation(self):
        results = [
            episode(num_agents=4, gold_count=2, target_gold=2, score=1950),
            episode(num_agents=4, gold_count=1, target_gold=2, score=940),
            episode(num_agents=4, gold_count=0, target_gold=2, score=-40),
            episode(
                num_agents=4, alive=False, escaped=False, gold_count=0, score=-4020
            ),
            episode(num_agents=4, escaped=False, steps=10, max_steps=10, score=-800),
        ]
        with patch.object(main, "run_episode", side_effect=results) as mock_run:
            report = main.format_benchmark(len(results), mode="multi", variant="none")

        self.assertIn("Benchmark (Multi Agent, variant=none) over 5 episodes:", report)
        for call in mock_run.call_args_list:
            self.assertEqual(call.kwargs.get("mode"), "multi")
            self.assertEqual(call.kwargs.get("variant"), "none")

        for name in (
            "Full Wins",
            "Partial Wins",
            "Safe Retreats",
            "Deaths",
            "Timeouts",
        ):
            self.assertRegex(report, rf"{re.escape(name)}:\s+1\s+\(20\.0%\)")

    def test_multi_extended_metrics_and_right_alignment(self):
        results = [
            episode(
                num_agents=4,
                alive=True,
                escaped=True,
                gold_count=1,
                gold_collected=2,
                gold_returned=1,
                target_gold=2,
                steps=10,
                max_steps=10,
                score=-100,
                total_actions=32,
                dead_agents=1,
                timed_out_agents=2,
                message_count=6,
            ),
            episode(
                num_agents=4,
                alive=False,
                escaped=False,
                gold_count=0,
                gold_collected=1,
                gold_returned=0,
                target_gold=2,
                steps=6,
                max_steps=10,
                score=-4024,
                total_actions=18,
                dead_agents=4,
                timed_out_agents=0,
                message_count=4,
            ),
        ]
        with patch.object(main, "run_episode", side_effect=results):
            report = main.format_benchmark(len(results), mode="multi", variant="none")

        lines = report.splitlines()
        self.assertEqual(
            lines[0], "Benchmark (Multi Agent, variant=none) over 2 episodes:"
        )
        self.assertEqual(len({len(line) for line in lines[1:]}), 1, msg=report)

        self.assertRegex(report, r"(?m)^  Partial Wins:\s+1\s+\(50\.0%\)")
        self.assertRegex(report, r"(?m)^  Deaths:\s+1\s+\(50\.0%\)")
        self.assertRegex(report, r"(?m)^  Average Score:\s+-2062\.00$")
        self.assertRegex(report, r"(?m)^  Average Steps:\s+8\.00$")
        self.assertRegex(report, r"(?m)^  Gold Collected:\s+3/4\s+\(75\.0%\)")
        self.assertRegex(report, r"(?m)^  Gold Returned:\s+1/4\s+\(25\.0%\)")
        self.assertRegex(report, r"(?m)^  Total Actions:\s+50$")
        self.assertRegex(report, r"(?m)^  Avg Actions/Ep:\s+25\.00$")
        self.assertRegex(report, r"(?m)^  Dead Agents/Ep:\s+2\.50$")
        self.assertRegex(report, r"(?m)^  Agent Death Rate:\s+5/8\s+\(62\.5%\)")
        self.assertRegex(report, r"(?m)^  Agent Survival:\s+3/8\s+\(37\.5%\)")
        self.assertRegex(report, r"(?m)^  Episodes w/ Death:\s+2\s+\(100\.0%\)")
        self.assertRegex(report, r"(?m)^  Timed-Out Agents:\s+2/8\s+\(25\.0%\)")
        self.assertRegex(report, r"(?m)^  Total Messages:\s+10$")
        self.assertRegex(report, r"(?m)^  Avg Messages/Ep:\s+5\.00$")

    def test_multi_episode_runs_four_distinct_agents(self):
        res = main.run_episode(seed=42, verbose=False, mode="multi", variant="none")
        self.assertEqual(res["variant"], "none")
        self.assertEqual(res["num_agents"], 4)
        self.assertIn("any_alive", res)
        self.assertIn("all_dead", res)
        self.assertEqual(res["alive"], not res["all_dead"])
        self.assertEqual(res["message_count"], 0)
        self.assertGreaterEqual(res["gold_collected"], res["gold_returned"])
        self.assertTrue(0 <= res["dead_agents"] <= 4)
        self.assertTrue(0 <= res["timed_out_agents"] <= 4 - res["dead_agents"])

        world, agents, _ = main._setup_world_and_agents(seed=42, mode="multi")
        orders = {tuple(a._get_neighbors((2, 2))) for a in agents.values()}
        self.assertEqual(len(orders), 4)

        # Spawn directions point into the board and match the agents' beliefs.
        for agent_id, agent in agents.items():
            with self.subTest(agent=agent_id):
                self.assertEqual(agent.direction, world.agents[agent_id].direction)
                self.assertIn(agent.direction, (Direction.EAST, Direction.NORTH))

    def test_multi_mode_world_rules(self):
        world, agents, _ = main._setup_world_and_agents(seed=42, mode="multi")
        self.assertEqual(world.wumpus_hp, 2)
        self.assertTrue(world.allow_arrow_resupply)
        self.assertEqual(len(agents), 4)


if __name__ == "__main__":
    unittest.main()
