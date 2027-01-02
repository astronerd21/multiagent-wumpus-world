import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from scripts import export_benchmark, plot_results

REPO_ROOT = Path(__file__).resolve().parent.parent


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
        "reachable_safe_cells": 10,
        "solvable_no_pits": True,
        "initial_wumpuses": 1,
        "pit_deaths": 0,
        "wumpus_deaths": 0,
        "shots": 0,
        "hits": 0,
        "wumpus_kills": 0,
        "unique_visited": 1,
        "move_actions": 0,
        "same_step_new_cell_collisions": 0,
        "belief_messages": 0,
        "coord_messages": 0,
        "agent_dead_messages": 0,
        "messages_by_type": {message_type: 0 for message_type in main.MessageType},
    }
    ep.update(changes)
    return ep


class EvaluationTests(unittest.TestCase):
    def _write_summary(self, path: Path, rows: list[dict]) -> Path:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=plot_results.REQUIRED_COLS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_derived_metrics_pair_wins_and_report_solvable_seed_sets(self):
        def ep(seed, outcome, steps, score, **changes):
            result = {
                col: 0
                for col in plot_results.EXTENDED_EPISODE_COLS
                if col not in ("seed", "outcome", "solvable_no_pits")
            }
            result.update(
                seed=seed,
                outcome=outcome,
                solvable_no_pits=True,
                steps=steps,
                score=score,
            )
            result.update(changes)
            return result

        rows = [
            {"mode": "multi", "variant": "none"},
            {"mode": "multi", "variant": "comm"},
        ]
        runs = [
            [
                ep(
                    1,
                    "Full Wins",
                    10,
                    5,
                    shots=4,
                    hits=2,
                    wumpus_kills=2,
                    initial_wumpuses=2,
                    unique_visited=3,
                    reachable_safe_cells=5,
                    move_actions=4,
                    same_step_new_cell_collisions=1,
                    belief_messages=2,
                    coord_messages=1,
                    message_type_cfp=1,
                ),
                ep(2, "Full Wins", 20, 15),
                ep(3, "Safe Retreats", 30, 25),
            ],
            [
                ep(1, "Full Wins", 12, 7),
                ep(2, "Safe Retreats", 25, 17),
                ep(3, "Full Wins", 35, 27),
            ],
        ]
        none_metrics, comm_metrics = plot_results._derive_episode_metrics(rows, runs)
        self.assertEqual(none_metrics["full_win_steps_mean"], 15)
        self.assertEqual(none_metrics["full_win_steps_median"], 15)
        self.assertEqual(none_metrics["paired_full_win_count"], 1)
        self.assertEqual(none_metrics["paired_full_win_steps_mean"], 10)
        self.assertEqual(comm_metrics["paired_full_win_steps_mean"], 12)
        self.assertEqual(none_metrics["score_mean"], 15)
        self.assertEqual(none_metrics["score_iqr"], 10)
        self.assertEqual(none_metrics["normalized_win_rate"], 2 / 3)
        self.assertEqual(none_metrics["uniquely_solved_seeds"], "2")
        self.assertEqual(none_metrics["missed_solvable_seeds"], "3")
        self.assertEqual(comm_metrics["uniquely_solved_seeds"], "3")
        self.assertEqual(comm_metrics["missed_solvable_seeds"], "2")
        self.assertEqual(none_metrics["arrows_per_kill"], 2)
        self.assertEqual(none_metrics["hit_rate"], 0.5)
        self.assertEqual(none_metrics["wumpus_kill_rate"], 1)
        self.assertEqual(none_metrics["coverage"], 0.6)
        self.assertEqual(none_metrics["move_actions_per_unique_cell"], 4 / 3)
        self.assertEqual(none_metrics["avg_message_type_cfp"], 1 / 3)

    def test_derived_metrics_zero_denominators_and_seed_validation(self):
        ep = {
            col: 0
            for col in plot_results.EXTENDED_EPISODE_COLS
            if col not in ("seed", "outcome", "solvable_no_pits")
        }
        ep.update(
            seed=5,
            outcome="Safe Retreats",
            solvable_no_pits=False,
            score=0,
            steps=10,
        )
        rows = [
            {"mode": "multi", "variant": "none"},
            {"mode": "multi", "variant": "comm"},
        ]
        details = plot_results._derive_episode_metrics(rows, [[ep], [dict(ep)]])
        for detail in details:
            self.assertEqual(detail["arrows_per_kill"], "n/a")
            self.assertEqual(detail["hit_rate"], 0.0)
            self.assertEqual(detail["normalized_win_rate"], 0.0)
            self.assertEqual(detail["full_win_steps_mean"], "n/a")
            self.assertEqual(detail["full_win_steps_median"], "n/a")
            self.assertEqual(detail["full_win_steps_std"], "n/a")
            self.assertEqual(detail["paired_full_win_steps_mean"], "n/a")
            self.assertEqual(detail["paired_full_win_steps_median"], "n/a")
            self.assertEqual(detail["paired_full_win_steps_std"], "n/a")

        with self.assertRaisesRegex(ValueError, "seeds must be unique"):
            plot_results._derive_episode_metrics(rows[:1], [[ep, dict(ep)]])
        with self.assertRaisesRegex(ValueError, "must match across compared runs"):
            plot_results._derive_episode_metrics(
                rows,
                [[ep], [{**ep, "seed": 6}]],
            )

        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp) / "summary.csv"
            with summary_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "mode",
                        "variant",
                        "episodes",
                        "uniquely_solved_seeds",
                        "missed_solvable_seeds",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "mode": "multi",
                        "variant": "none",
                        "episodes": 1,
                        "uniquely_solved_seeds": "",
                        "missed_solvable_seeds": "5",
                    }
                )
            plot_results._append_metrics_to_summary(summary_path, details)
            plot_results._write_detailed_metrics(
                Path(tmp) / "detailed_metrics.csv", details
            )
            with summary_path.open(encoding="utf-8", newline="") as handle:
                summary_fields = csv.DictReader(handle).fieldnames
            with (Path(tmp) / "detailed_metrics.csv").open(
                encoding="utf-8", newline=""
            ) as handle:
                detailed_fields = csv.DictReader(handle).fieldnames
            self.assertNotIn("uniquely_solved_seeds", summary_fields)
            self.assertNotIn("missed_solvable_seeds", summary_fields)
            self.assertIn("uniquely_solved_seeds", detailed_fields)
            self.assertIn("missed_solvable_seeds", detailed_fields)

    def test_export_schema_metadata_and_aggregation(self):
        data = {
            ("single", 0): make_ep(
                0,
                "single",
                gold_count=2,
                gold_collected=2,
                gold_returned=2,
                score=1900,
                steps=20,
                total_actions=20,
            ),
            ("single", 1): make_ep(
                1,
                "single",
                alive=False,
                escaped=False,
                dead_agents=1,
                score=-1010,
                steps=10,
                total_actions=10,
            ),
            ("single", 2): make_ep(
                2,
                "single",
                gold_count=1,
                gold_collected=1,
                gold_returned=1,
                score=980,
                steps=20,
                total_actions=20,
            ),
            ("single", 3): make_ep(3, "single", score=-10, steps=10, total_actions=10),
            ("multi", 0): make_ep(
                0,
                "multi",
                gold_count=1,
                gold_collected=2,
                gold_returned=1,
                dead_agents=1,
                score=-200,
                steps=20,
                total_actions=60,
                message_count=4,
            ),
            ("multi", 1): make_ep(
                1,
                "multi",
                timed_out_agents=1,
                score=-40,
                steps=100,
                total_actions=40,
                message_count=0,
            ),
            ("multi", 2): make_ep(
                2,
                "multi",
                alive=False,
                escaped=False,
                dead_agents=4,
                score=-4000,
                steps=15,
                total_actions=40,
                message_count=2,
            ),
            ("multi", 3): make_ep(
                3,
                "multi",
                escaped=False,
                dead_agents=1,
                timed_out_agents=3,
                score=-760,
                steps=100,
                total_actions=260,
                message_count=6,
            ),
        }
        mock = lambda seed, verbose, mode, variant: data[(mode, seed)]

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "evaluations"
            with patch.object(main, "run_episode", side_effect=mock):
                summary_path = export_benchmark.export_benchmarks(
                    [("single", "none"), ("multi", "none")],
                    episodes=4,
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
                [r["outcome"] for r in ep_rows],
                ["Partial Wins", "Safe Retreats", "Deaths", "Timeouts"],
            )
            self.assertIn("solvable_no_pits", ep_reader.fieldnames)
            self.assertIn("message_type_cfp", ep_reader.fieldnames)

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
        self.assertEqual(single_row["partial_wins"], "1")
        self.assertEqual(single_row["safe_retreats"], "1")
        self.assertEqual(single_row["deaths"], "1")
        self.assertEqual(single_row["timeouts"], "0")
        self.assertEqual(single_row["avg_score"], "465.0")
        self.assertEqual(single_row["avg_steps"], "15.0")
        self.assertEqual(single_row["gold_returned_rate"], "0.375")
        self.assertEqual(single_row["agent_death_rate"], "0.25")
        self.assertTrue(single_row["timestamp"])

        self.assertEqual(
            multi_row["wumpus_hp"], str(main.MULTI_WORLD_CONFIG["wumpus_hp"])
        )
        self.assertEqual(multi_row["allow_arrow_resupply"], "True")
        self.assertEqual(multi_row["seed_start"], "0")
        self.assertEqual(multi_row["seed_end"], "3")
        self.assertEqual(multi_row["full_wins"], "0")
        self.assertEqual(multi_row["partial_wins"], "1")
        self.assertEqual(multi_row["safe_retreats"], "1")
        self.assertEqual(multi_row["deaths"], "1")
        self.assertEqual(multi_row["timeouts"], "1")
        self.assertEqual(multi_row["avg_score"], "-1250.0")
        self.assertEqual(multi_row["avg_steps"], "58.75")
        self.assertEqual(multi_row["gold_returned_rate"], "0.125")
        self.assertEqual(multi_row["agent_death_rate"], "0.375")
        self.assertEqual(multi_row["avg_actions_per_ep"], "100.0")
        self.assertEqual(multi_row["avg_messages_per_ep"], "3.0")

    def test_export_deduplicates_specs_and_prevents_partial_export(self):
        unimplemented = next(
            (v for v in main.VALID_VARIANTS if v not in main.IMPLEMENTED_VARIANTS), None
        )
        bad_variant = unimplemented or "unknown"
        expected_exc = NotImplementedError if unimplemented else ValueError

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "evaluations"
            with patch.object(main, "run_episode") as run_mock:
                with self.assertRaises(expected_exc):
                    export_benchmark.export_benchmarks(
                        [("single", "none"), ("multi", bad_variant)],
                        episodes=2,
                        output_dir=out,
                    )
                run_mock.assert_not_called()
            self.assertFalse(out.exists())

            with patch.object(
                main,
                "run_episode",
                side_effect=lambda seed, verbose, mode, variant: make_ep(
                    seed, mode, gold_count=2, gold_collected=2, gold_returned=2
                ),
            ):
                summary_path = export_benchmark.export_benchmarks(
                    [("single", "none"), ("single", "none")],
                    episodes=1,
                    output_dir=out,
                )
            with summary_path.open(encoding="utf-8", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)

    def test_export_rejects_invalid_episodes_and_negative_start_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for count in (0, -2):
                with self.assertRaisesRegex(ValueError, "greater than zero"):
                    export_benchmark.export_benchmarks(
                        [("single", "none")], episodes=count, output_dir=out
                    )
            with self.assertRaisesRegex(ValueError, "must not be negative"):
                export_benchmark.export_benchmarks(
                    [("single", "none")], episodes=1, start_seed=-3, output_dir=out
                )

    def test_export_raises_on_missing_episode_metric(self):
        result = make_ep(0, "single")
        del result["shots"]
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(main, "run_episode", return_value=result):
                with self.assertRaises(KeyError):
                    export_benchmark.export_benchmarks(
                        [("single", "none")],
                        episodes=1,
                        output_dir=Path(tmp) / "evaluations",
                    )

    def test_export_cli_reports_errors_without_traceback(self):
        unimplemented = next(
            (v for v in main.VALID_VARIANTS if v not in main.IMPLEMENTED_VARIANTS), None
        )
        bad_run = f"multi:{unimplemented or 'unknown'}"

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "evaluations"
            for extra_args in (
                ["--runs", "single:none", bad_run, "--episodes", "1"],
                ["--runs", "single:none", "--start-seed", "-3", "--episodes", "1"],
            ):
                with self.subTest(args=extra_args):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "scripts/export_benchmark.py",
                            *extra_args,
                            "--output-dir",
                            str(out),
                        ],
                        cwd=REPO_ROOT,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertNotIn("Traceback", proc.stderr)
                    self.assertFalse(out.exists())

    def test_plot_input_validation(self):
        valid = {
            "mode": "single",
            "variant": "none",
            "episodes": "10",
            "full_wins": "5",
            "partial_wins": "2",
            "safe_retreats": "1",
            "deaths": "1",
            "timeouts": "1",
            "agent_death_rate": "0.1",
            "gold_returned_rate": "0.6",
            "avg_messages_per_ep": "0.0",
            "avg_score": "500.0",
            "avg_steps": "40.0",
            "avg_actions_per_ep": "40.0",
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                plot_results.load_summary(p / "missing.csv")

            bad_cols = p / "bad_cols.csv"
            bad_cols.write_text("mode,variant\nsingle,none\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing columns"):
                plot_results.load_summary(bad_cols)

            empty = self._write_summary(p / "empty.csv", [])
            with self.assertRaisesRegex(ValueError, "No data rows"):
                plot_results.load_summary(empty)

            cases = [
                ({**valid, "episodes": "0"}, "greater than zero"),
                ({**valid, "deaths": "-1"}, "must not be negative"),
                ({**valid, "deaths": "5"}, "outcome sum"),
                ({**valid, "avg_score": "nan"}, "non-finite"),
                ({**valid, "full_wins": "abc"}, "invalid integer"),
                ({**valid, "agent_death_rate": "1.2"}, "between 0 and 1"),
                ({**valid, "avg_messages_per_ep": "-0.5"}, "must not be negative"),
            ]
            for idx, (row, pattern) in enumerate(cases):
                with self.subTest(pattern=pattern):
                    csv_path = self._write_summary(p / f"bad_{idx}.csv", [row])
                    with self.assertRaisesRegex(ValueError, pattern):
                        plot_results.load_summary(csv_path)

    def test_plot_distributions_validates_episode_csvs(self):
        row_single = {
            "mode": "single",
            "variant": "none",
            "episodes": "2",
            "full_wins": "2",
            "partial_wins": "0",
            "safe_retreats": "0",
            "deaths": "0",
            "timeouts": "0",
            "agent_death_rate": "0.0",
            "gold_returned_rate": "1.0",
            "avg_messages_per_ep": "0.0",
            "avg_score": "1000.0",
            "avg_steps": "10.0",
            "avg_actions_per_ep": "10.0",
        }
        row_multi = {**row_single, "mode": "multi"}

        with tempfile.TemporaryDirectory() as tmp:
            eval_dir, assets_dir = Path(tmp) / "evaluations", Path(tmp) / "assets"
            eval_dir.mkdir()
            summary = self._write_summary(
                eval_dir / "summary.csv", [row_single, row_multi]
            )

            (eval_dir / "single_none.csv").write_text(
                "score,steps\n1000,10\n1000,10\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Missing episode CSV"):
                plot_results.generate_plots(summary, assets_dir)

            (eval_dir / "multi_none.csv").write_text(
                "score,steps\n1000,10\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "expected 2 episodes"):
                plot_results.generate_plots(summary, assets_dir)

            (eval_dir / "multi_none.csv").write_text(
                "score\n1000\n1000\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "missing columns"):
                plot_results.generate_plots(summary, assets_dir)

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
            self.assertEqual(len(paths), 6)
            for path in paths:
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertTrue((eval_dir / "detailed_metrics.csv").exists())
            with summary.open(encoding="utf-8", newline="") as f:
                summary_fields = csv.DictReader(f).fieldnames
                self.assertIn("normalized_win_rate", summary_fields)
                self.assertNotIn("uniquely_solved_seeds", summary_fields)
                self.assertNotIn("missed_solvable_seeds", summary_fields)
            with (eval_dir / "detailed_metrics.csv").open(
                encoding="utf-8", newline=""
            ) as f:
                details_fields = csv.DictReader(f).fieldnames
                self.assertIn("uniquely_solved_seeds", details_fields)
                self.assertIn("missed_solvable_seeds", details_fields)

            standalone = self._write_summary(
                Path(tmp) / "summary_only.csv",
                [
                    {
                        "mode": "single",
                        "variant": "none",
                        "episodes": "2",
                        "full_wins": "2",
                        "partial_wins": "0",
                        "safe_retreats": "0",
                        "deaths": "0",
                        "timeouts": "0",
                        "agent_death_rate": "0.0",
                        "gold_returned_rate": "1.0",
                        "avg_messages_per_ep": "0.0",
                        "avg_score": "1000.0",
                        "avg_steps": "10.0",
                        "avg_actions_per_ep": "10.0",
                    }
                ],
            )
            paths_only = plot_results.generate_plots(
                standalone, Path(tmp) / "assets_only"
            )
            self.assertEqual(len(paths_only), 3)


if __name__ == "__main__":
    unittest.main()
