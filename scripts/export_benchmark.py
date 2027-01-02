"""Export benchmark results to CSV files in evaluations/."""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import main

OUTCOME_COLS = {
    "Full Wins": "full_wins",
    "Partial Wins": "partial_wins",
    "Safe Retreats": "safe_retreats",
    "Deaths": "deaths",
    "Timeouts": "timeouts",
}
EPISODE_FIELDS = (
    "seed",
    "mode",
    "variant",
    "outcome",
    "steps",
    "max_steps",
    "num_agents",
    "alive",
    "escaped",
    "gold_count",
    "gold_collected",
    "gold_returned",
    "target_gold",
    "score",
    "total_actions",
    "dead_agents",
    "timed_out_agents",
    "message_count",
    "reachable_safe_cells",
    "solvable_no_pits",
    "initial_wumpuses",
    "pit_deaths",
    "wumpus_deaths",
    "shots",
    "hits",
    "wumpus_kills",
    "unique_visited",
    "move_actions",
    "same_step_new_cell_collisions",
    "belief_messages",
    "coord_messages",
    "agent_dead_messages",
    *(f"message_type_{message_type.name.lower()}" for message_type in main.MessageType),
)
SUMMARY_FIELDS = (
    "mode",
    "variant",
    "seed_start",
    "seed_end",
    "episodes",
    "wumpus_hp",
    "allow_arrow_resupply",
    "timestamp",
    *OUTCOME_COLS.values(),
    "avg_score",
    "avg_steps",
    "gold_returned_rate",
    "agent_death_rate",
    "avg_actions_per_ep",
    "avg_messages_per_ep",
)


def classify_outcome(r: dict) -> str:
    """Classify an episode using the same rules as main.format_benchmark()."""
    if r["gold_count"] < 0 or r["target_gold"] < 0:
        raise ValueError("gold counts must not be negative")
    if r["gold_count"] > r["target_gold"]:
        raise ValueError("gold_count cannot exceed target_gold")

    if not r["alive"]:
        return "Deaths"
    if r["escaped"]:
        if r["gold_count"] >= r["target_gold"]:
            return "Full Wins"
        return "Partial Wins" if r["gold_count"] > 0 else "Safe Retreats"
    if r["steps"] >= r["max_steps"]:
        return "Timeouts"
    raise ValueError("episode ended without escape, death, or timeout")


def parse_run_specs(raw_specs: list[str] | None) -> list[tuple[str, str]]:
    if not raw_specs:
        return [("single", "none"), *(("multi", v) for v in main.IMPLEMENTED_VARIANTS)]

    specs: list[tuple[str, str]] = []
    for raw in raw_specs:
        parts = raw.strip().lower().split(":")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"Invalid run spec {raw!r}. Use <mode>:<variant>, e.g. single:none multi:none."
            )
        pair = (parts[0], parts[1])
        if pair not in specs:
            specs.append(pair)
    return specs


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_benchmarks(
    run_specs: list[tuple[str, str]],
    episodes: int = 500,
    start_seed: int = 0,
    output_dir: Path = REPO_ROOT / "evaluations",
) -> Path:
    if episodes <= 0:
        raise ValueError("episodes must be greater than zero")
    if start_seed < 0:
        raise ValueError("start_seed must not be negative")
    if not run_specs:
        raise ValueError("run_specs must not be empty")

    unique_specs: list[tuple[str, str]] = []
    for mode, variant in run_specs:
        main._validate_mode_and_variant(mode, variant)
        pair = (mode, variant)
        if pair not in unique_specs:
            unique_specs.append(pair)

    out_dir = Path(output_dir)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pending_episode_csvs: list[tuple[Path, list[dict]]] = []
    summary_rows: list[dict] = []

    for mode, variant in unique_specs:
        results = [
            main.run_episode(seed=s, verbose=False, mode=mode, variant=variant)
            for s in range(start_seed, start_seed + episodes)
        ]

        counts = {col: 0 for col in OUTCOME_COLS.values()}
        ep_rows: list[dict] = []
        for r in results:
            outcome = classify_outcome(r)
            counts[OUTCOME_COLS[outcome]] += 1
            row = {
                k: r[k]
                for k in EPISODE_FIELDS
                if k != "outcome" and not k.startswith("message_type_")
            }
            row.update(
                {
                    f"message_type_{message_type.name.lower()}": r[
                        "messages_by_type"
                    ][message_type]
                    for message_type in main.MessageType
                }
            )
            ep_rows.append(row | {"outcome": outcome})
        pending_episode_csvs.append((out_dir / f"{mode}_{variant}.csv", ep_rows))

        cfg = main.SINGLE_WORLD_CONFIG if mode == "single" else main.MULTI_WORLD_CONFIG
        total_target = sum(r["target_gold"] for r in results)
        total_runs = sum(r["num_agents"] for r in results)
        summary_rows.append(
            {
                "mode": mode,
                "variant": variant,
                "seed_start": start_seed,
                "seed_end": start_seed + episodes - 1,
                "episodes": episodes,
                "wumpus_hp": cfg["wumpus_hp"],
                "allow_arrow_resupply": cfg["allow_arrow_resupply"],
                "timestamp": timestamp,
                **counts,
                "avg_score": round(sum(r["score"] for r in results) / episodes, 2),
                "avg_steps": round(sum(r["steps"] for r in results) / episodes, 2),
                "gold_returned_rate": (
                    round(sum(r["gold_returned"] for r in results) / total_target, 4)
                    if total_target
                    else 0.0
                ),
                "agent_death_rate": (
                    round(sum(r["dead_agents"] for r in results) / total_runs, 4)
                    if total_runs
                    else 0.0
                ),
                "avg_actions_per_ep": round(
                    sum(r["total_actions"] for r in results) / episodes, 2
                ),
                "avg_messages_per_ep": round(
                    sum(r["message_count"] for r in results) / episodes, 2
                ),
            }
        )

    for path, rows in pending_episode_csvs:
        write_csv(path, EPISODE_FIELDS, rows)
    summary_path = out_dir / "summary.csv"
    write_csv(summary_path, SUMMARY_FIELDS, summary_rows)
    return summary_path


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export Wumpus World benchmarks to CSV."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        help="Pairs like single:none multi:none (default: all implemented).",
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "evaluations")
    args = parser.parse_args(argv)

    try:
        specs = parse_run_specs(args.runs)
        summary_path = export_benchmarks(
            specs, args.episodes, args.start_seed, args.output_dir
        )
    except (ValueError, NotImplementedError) as exc:
        parser.error(str(exc))

    print(f"Exported to {summary_path.parent} (summary: {summary_path.name})")


if __name__ == "__main__":
    main_cli()
