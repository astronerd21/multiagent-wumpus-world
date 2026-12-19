import re
import unittest
from unittest.mock import patch

import main


def episode(**changes):
    result = {
        "alive": True,
        "escaped": True,
        "gold_count": 0,
        "target_gold": 2,
        "steps": 5,
        "max_steps": 10,
        "score": 0,
    }
    result.update(changes)
    return result


class BenchmarkTests(unittest.TestCase):
    def report(self, results):
        with patch.object(main, "run_episode", side_effect=results):
            return main.format_benchmark(len(results))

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
        self.assertTrue(result["escaped"])
        self.assertEqual(result["score"], 2000 - result["steps"])
        self.assertEqual(result["max_steps"], 30)

    def test_single_mode_world_rules(self):
        world, agents, _ = main._setup_world_and_agents(seed=42, mode="single")
        self.assertEqual(world.wumpus_hp, 1)
        self.assertFalse(world.allow_arrow_resupply)
        self.assertEqual(len(agents), 1)


class MultiAgentBenchmarkTests(unittest.TestCase):
    def test_multi_mode_outcomes_and_aggregation(self):
        results = [
            episode(gold_count=2, target_gold=2, score=1950),
            episode(gold_count=1, target_gold=2, score=940),
            episode(gold_count=0, target_gold=2, score=-40),
            episode(alive=False, escaped=False, gold_count=0, score=-4020),
            episode(escaped=False, steps=10, max_steps=10, score=-800),
        ]
        with patch.object(main, "run_episode", side_effect=results) as mock_run:
            report = main.format_benchmark(len(results), mode="multi")

        self.assertIn("Benchmark (Multi Agent) over 5 episodes:", report)
        for call in mock_run.call_args_list:
            self.assertEqual(call.kwargs.get("mode"), "multi")

        for name in (
            "Full Wins",
            "Partial Wins",
            "Safe Retreats",
            "Deaths",
            "Timeouts",
        ):
            self.assertRegex(report, rf"{re.escape(name)}:\s+1\s+\(20\.0%\)")

    def test_multi_episode_runs_four_distinct_agents(self):
        from src.environment.models import Direction

        res = main.run_episode(seed=42, verbose=False, mode="multi")
        self.assertIn("any_alive", res)
        self.assertIn("all_dead", res)
        self.assertEqual(res["alive"], not res["all_dead"])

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
