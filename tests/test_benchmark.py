import os
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import main
from src.environment.models import Action, Direction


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

        for future_variant in ("comm", "cnp", "planning"):
            with self.subTest(variant=future_variant):
                with self.assertRaisesRegex(ValueError, "only supported in multi"):
                    main.run_episode(
                        seed=42, verbose=False, mode="single", variant=future_variant
                    )
                with self.assertRaises(NotImplementedError):
                    main.run_episode(
                        seed=42, verbose=False, mode="multi", variant=future_variant
                    )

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

        proc_unimplemented = self._run_cli("--mode", "multi", "--variant", "comm")
        self.assertNotEqual(proc_unimplemented.returncode, 0)
        self.assertIn("not implemented yet", proc_unimplemented.stderr)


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
