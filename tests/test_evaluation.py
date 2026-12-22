import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from scripts import export_benchmark, plot_results


def make_ep(seed: int, mode: str, **changes) -> dict:
    n = 1 if mode == "single" else 4
    ep = {
        "seed": seed,
        "mode": mode,
        "variant": "none",
        "steps": 10,
        "max_steps": 100,
        "num_agents": n,
        "alive": True,
        "escaped": True,
        "gold_count": 0,
        "gold_collected": 0,
        "gold_returned": 0,
        "target_gold": 2,
        "score": 0,
        "total_actions": 10 * n,
        "dead_agents": 0,
        "timed_out_agents": 0,
        "message_count": 0,
    }
    ep.update(changes)
    return ep


class EvaluationTests(unittest.TestCase):
    def test_export_schema_metadata_and_aggregation(self):
        data = {
            ("single", 0): make_ep(
                0, "single", gold_count=2, gold_collected=2, gold_returned=2, score=1900
            ),
            ("single", 1): make_ep(
                1, "single", alive=False, escaped=False, dead_agents=1, score=-1010
            ),
            ("multi", 0): make_ep(
                0,
                "multi",
                gold_count=1,
                gold_collected=2,
                gold_returned=1,
                dead_agents=1,
                score=-200,
                message_count=4,
            ),
            ("multi", 1): make_ep(
                1,
                "multi",
                escaped=False,
                steps=100,
                dead_agents=1,
                timed_out_agents=3,
                score=-800,
                message_count=2,
            ),
        }
        mock = lambda seed, verbose, mode, variant: data[(mode, seed)]

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "evaluations"
            with patch.object(main, "run_episode", side_effect=mock):
                summary_path = export_benchmark.export_benchmarks(
                    [("single", "none"), ("multi", "none")],
                    episodes=2,
                    start_seed=0,
                    output_dir=out,
                )

            with (out / "multi_none.csv").open(encoding="utf-8", newline="") as f:
                ep_reader = csv.DictReader(f)
                self.assertEqual(
                    tuple(ep_reader.fieldnames or ()), export_benchmark.EPISODE_FIELDS
                )
                ep_rows = list(ep_reader)
            self.assertEqual(
                [r["outcome"] for r in ep_rows], ["Partial Wins", "Timeouts"]
            )

            with summary_path.open(encoding="utf-8", newline="") as f:
                sum_reader = csv.DictReader(f)
                self.assertEqual(
                    tuple(sum_reader.fieldnames or ()), export_benchmark.SUMMARY_FIELDS
                )
                single_row, multi_row = list(sum_reader)

        self.assertEqual(
            single_row["wumpus_hp"], str(main.SINGLE_WORLD_CONFIG["wumpus_hp"])
        )
        self.assertEqual(single_row["allow_arrow_resupply"], "False")
        self.assertEqual(single_row["full_wins"], "1")
        self.assertEqual(single_row["deaths"], "1")
        self.assertEqual(single_row["gold_returned_rate"], "0.5")
        self.assertEqual(single_row["agent_death_rate"], "0.5")
        self.assertTrue(single_row["timestamp"])

        self.assertEqual(
            multi_row["wumpus_hp"], str(main.MULTI_WORLD_CONFIG["wumpus_hp"])
        )
        self.assertEqual(multi_row["allow_arrow_resupply"], "True")
        self.assertEqual(multi_row["seed_start"], "0")
        self.assertEqual(multi_row["seed_end"], "1")
        self.assertEqual(multi_row["avg_score"], "-500.0")
        self.assertEqual(multi_row["gold_returned_rate"], "0.25")
        self.assertEqual(multi_row["agent_death_rate"], "0.25")
        self.assertEqual(multi_row["avg_messages_per_ep"], "3.0")

    def test_export_rejects_nonpositive_episodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                export_benchmark.export_benchmarks(
                    [("single", "none")], episodes=0, output_dir=Path(tmp)
                )

    def test_plot_input_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                plot_results.load_summary(p / "missing.csv")

            bad = p / "bad.csv"
            bad.write_text("mode,variant\nsingle,none\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing columns"):
                plot_results.load_summary(bad)

            empty = p / "empty.csv"
            empty.write_text(
                ",".join(plot_results.REQUIRED_COLS) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "No data rows"):
                plot_results.load_summary(empty)

    def test_generate_plots_writes_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir, assets_dir = Path(tmp) / "evaluations", Path(tmp) / "assets"
            with patch.object(
                main,
                "run_episode",
                side_effect=lambda seed, verbose, mode, variant: make_ep(
                    seed, mode, gold_count=2, gold_collected=2, gold_returned=2
                ),
            ):
                summary = export_benchmark.export_benchmarks(
                    [("single", "none"), ("multi", "none")],
                    episodes=2,
                    output_dir=eval_dir,
                )
            paths = plot_results.generate_plots(summary, assets_dir)
            self.assertEqual(len(paths), 4)
            for path in paths:
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
