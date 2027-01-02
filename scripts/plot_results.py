"""Generate evaluation comparison charts in assets/ from evaluations/ CSVs."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from statistics import mean, median, pstdev
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.communication.message_bus import MessageType

MUTED = "#5C6370"
SINGLE_COLOR = "#5C6370"
MULTI_COLOR = "#2B7A78"

OUTCOMES = (
    ("full_wins", "Full Wins", "#2B7A78", "white"),
    ("partial_wins", "Partial Wins", "#73B3A8", "#1A202C"),
    ("safe_retreats", "Safe Retreats", "#6C8EAD", "white"),
    ("deaths", "Deaths", "#C0392B", "white"),
    ("timeouts", "Timeouts", "#D9822B", "white"),
)
REQUIRED_COLS = (
    "mode",
    "variant",
    "episodes",
    *(c for c, _, _, _ in OUTCOMES),
    "agent_death_rate",
    "gold_returned_rate",
    "avg_messages_per_ep",
    "avg_score",
    "avg_steps",
    "avg_actions_per_ep",
)
VARIANT_LABELS = {
    "none": "None (A)",
    "comm": "Comm (B)",
    "cnp": "CNP (C)",
    "planning": "Planning (D)",
}


def _parse_int(raw: str | None, col: str, row_num: int, source: str) -> int:
    text = (raw or "").strip()
    if not text:
        raise ValueError(f"{source} row {row_num}: missing integer for '{col}'")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(
            f"{source} row {row_num}: invalid integer for '{col}': {raw!r}"
        ) from exc


def _parse_float(raw: str | None, col: str, row_num: int, source: str) -> float:
    text = (raw or "").strip()
    if not text:
        raise ValueError(f"{source} row {row_num}: missing number for '{col}'")
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(
            f"{source} row {row_num}: invalid number for '{col}': {raw!r}"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"{source} row {row_num}: non-finite value for '{col}': {raw!r}"
        )
    return value


def load_summary(path: Path) -> list[dict]:
    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLS if c not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"Missing columns: {', '.join(missing)}")
        raw_rows = list(reader)
    if not raw_rows:
        raise ValueError(f"No data rows in {path}")

    rows: list[dict] = []
    for row_num, raw in enumerate(raw_rows, start=2):
        mode = (raw.get("mode") or "").strip()
        variant = (raw.get("variant") or "").strip()
        if not mode or not variant:
            raise ValueError(
                f"{path.name} row {row_num}: 'mode' and 'variant' must not be empty"
            )

        episodes = _parse_int(raw.get("episodes"), "episodes", row_num, path.name)
        if episodes <= 0:
            raise ValueError(
                f"{path.name} row {row_num}: 'episodes' must be greater than zero"
            )

        outcomes: dict[str, int] = {}
        for col, _, _, _ in OUTCOMES:
            val = _parse_int(raw.get(col), col, row_num, path.name)
            if val < 0:
                raise ValueError(
                    f"{path.name} row {row_num}: '{col}' must not be negative"
                )
            outcomes[col] = val
        if sum(outcomes.values()) != episodes:
            raise ValueError(
                f"{path.name} row {row_num}: outcome sum ({sum(outcomes.values())}) "
                f"!= episodes ({episodes})"
            )

        death_rate = _parse_float(
            raw.get("agent_death_rate"), "agent_death_rate", row_num, path.name
        )
        gold_rate = _parse_float(
            raw.get("gold_returned_rate"), "gold_returned_rate", row_num, path.name
        )
        if not (0.0 <= death_rate <= 1.0):
            raise ValueError(
                f"{path.name} row {row_num}: 'agent_death_rate' must be between 0 and 1"
            )
        if not (0.0 <= gold_rate <= 1.0):
            raise ValueError(
                f"{path.name} row {row_num}: 'gold_returned_rate' must be between 0 and 1"
            )

        avg_messages = _parse_float(
            raw.get("avg_messages_per_ep"), "avg_messages_per_ep", row_num, path.name
        )
        avg_steps = _parse_float(raw.get("avg_steps"), "avg_steps", row_num, path.name)
        avg_actions = _parse_float(
            raw.get("avg_actions_per_ep"), "avg_actions_per_ep", row_num, path.name
        )
        if avg_messages < 0 or avg_steps < 0 or avg_actions < 0:
            raise ValueError(
                f"{path.name} row {row_num}: averages for messages, steps, and actions "
                "must not be negative"
            )
        avg_score = _parse_float(raw.get("avg_score"), "avg_score", row_num, path.name)

        rows.append(
            {
                "mode": mode,
                "variant": variant,
                "episodes": episodes,
                **outcomes,
                "agent_death_rate": death_rate,
                "gold_returned_rate": gold_rate,
                "avg_messages_per_ep": avg_messages,
                "avg_score": avg_score,
                "avg_steps": avg_steps,
                "avg_actions_per_ep": avg_actions,
            }
        )
    return rows


def _run_label(row: dict, show_n: bool) -> str:
    base = (
        "Single\n(Baseline)"
        if row["mode"] == "single"
        else f"Multi\n{VARIANT_LABELS.get(row['variant'], row['variant'])}"
    )
    return f"{base}\n(n={row['episodes']})" if show_n else base


def _style_ax(ax) -> None:
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _round_up(val: float, step: float) -> float:
    return math.ceil(val / step) * step


def _plot_outcomes(
    rows: list[dict], labels: list[str], subtitle: str, path: Path
) -> None:
    x = list(range(len(rows)))
    width = 0.44 if len(rows) <= 2 else 0.56
    has_multi = any(r["mode"] != "single" for r in rows)
    fig, ax = plt.subplots(figsize=(max(6.8, 1.5 * len(rows) + 3.2), 5.2))
    bottom = [0.0] * len(rows)

    for col, label, color, text_color in OUTCOMES:
        vals = [r[col] / r["episodes"] * 100 for r in rows]
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.6,
        )
        for xi, v, b in zip(x, vals, bottom):
            if v >= 5.0:
                ax.text(
                    xi,
                    b + v / 2,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=text_color,
                )
        bottom = [b + v for b, v in zip(bottom, vals)]

    ax.set_xticks(x, labels, fontsize=9)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of Episodes (%)")
    _style_ax(ax)
    ax.legend(
        ncol=len(OUTCOMES),
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
        loc="lower center",
        fontsize=8.5,
    )
    fig.suptitle("Episode Outcomes Comparison", y=0.97, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.91, subtitle, ha="center", va="center", fontsize=9, color=MUTED)
    if has_multi:
        fig.text(
            0.5,
            0.02,
            "Note: In multi-agent runs, 'Deaths' means all agents died "
            "(per-agent rate is shown in Key Metrics).",
            ha="center",
            fontsize=8.2,
            color=MUTED,
        )
        fig.tight_layout(rect=(0, 0.05, 1, 0.86))
    else:
        fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _plot_key_metrics(
    rows: list[dict], labels: list[str], subtitle: str, path: Path
) -> None:
    x = list(range(len(rows)))
    width = 0.46 if len(rows) <= 2 else 0.56
    panels = (
        (
            "Agent Death Rate",
            "Rate (%)",
            [r["agent_death_rate"] * 100 for r in rows],
            "#C0392B",
            "{:.1f}%",
            True,
        ),
        (
            "Gold Returned",
            "Share (%)",
            [r["gold_returned_rate"] * 100 for r in rows],
            "#2B7A78",
            "{:.1f}%",
            True,
        ),
        (
            "Avg Messages / Ep",
            "Messages",
            [r["avg_messages_per_ep"] for r in rows],
            "#6C8EAD",
            "{:.2f}",
            False,
        ),
    )

    fig, axes = plt.subplots(1, 3, figsize=(max(10.5, 2.1 * len(rows) + 5.0), 4.8))
    for ax, (title, ylabel, vals, color, fmt, is_pct) in zip(axes, panels):
        bars = ax.bar(
            x, vals, width=width, color=color, edgecolor="white", linewidth=0.6
        )
        labels_txt = ax.bar_label(
            bars, labels=[fmt.format(v) for v in vals], padding=3, fontsize=8.5
        )
        for txt in labels_txt:
            txt.set_clip_on(False)
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.set_xlim(-0.55, len(rows) - 0.45)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        if is_pct:
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
        else:
            msg_max = max(vals)
            y_max = (
                1.0
                if msg_max == 0
                else _round_up(msg_max * 1.15, 1.0 if msg_max <= 10 else 5.0)
            )
            ax.set_ylim(0, y_max)
        _style_ax(ax)

    fig.suptitle("Key Metrics Comparison", y=0.98, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.915, subtitle, ha="center", va="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _plot_efficiency(
    rows: list[dict], labels: list[str], subtitle: str, path: Path
) -> None:
    x = list(range(len(rows)))
    width = 0.46 if len(rows) <= 2 else 0.56
    colors = [SINGLE_COLOR if r["mode"] == "single" else MULTI_COLOR for r in rows]
    panels = (
        ("Avg Score", "Score", [r["avg_score"] for r in rows], "{:.1f}"),
        ("Avg Steps", "Steps", [r["avg_steps"] for r in rows], "{:.1f}"),
        (
            "Avg Actions / Ep",
            "Actions",
            [r["avg_actions_per_ep"] for r in rows],
            "{:.1f}",
        ),
    )

    fig, axes = plt.subplots(1, 3, figsize=(max(10.5, 2.1 * len(rows) + 5.0), 5.0))
    for ax, (title, ylabel, vals, fmt) in zip(axes, panels):
        bars = ax.bar(
            x, vals, width=width, color=colors, edgecolor="white", linewidth=0.6
        )
        labels_txt = ax.bar_label(
            bars, labels=[fmt.format(v) for v in vals], padding=3, fontsize=8.5
        )
        for txt in labels_txt:
            txt.set_clip_on(False)
        if title == "Avg Score":
            abs_max = max((abs(v) for v in vals), default=0.0)
            step = 250 if abs_max <= 1500 else 500
            limit = max(step, _round_up(abs_max * 1.15, step))
            ax.set_ylim(-limit, limit)
            ax.axhline(0, color=MUTED, linewidth=0.8)
        else:
            step = 50 if title == "Avg Steps" else 100
            y_max = max(step, _round_up(max(vals) * 1.15, step))
            ax.set_ylim(0, y_max)
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.set_xlim(-0.55, len(rows) - 0.45)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        _style_ax(ax)

    fig.suptitle("Efficiency Comparison", y=0.98, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.915, subtitle, ha="center", va="center", fontsize=9, color=MUTED)
    fig.text(
        0.5,
        0.02,
        "Note: Score and Actions sum across all agents (Single: 1 agent; Multi: 4 agents).",
        ha="center",
        fontsize=8.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.89))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _plot_distributions(
    rows: list[dict], labels: list[str], eval_dir: Path, subtitle: str, path: Path
) -> bool:
    present_entries = [
        (row, label, eval_dir / f"{row['mode']}_{row['variant']}.csv")
        for row, label in zip(rows, labels)
        if (eval_dir / f"{row['mode']}_{row['variant']}.csv").exists()
    ]
    if not present_entries:
        return False

    if len(present_entries) != len(rows):
        missing = [
            f"{row['mode']}_{row['variant']}.csv"
            for row in rows
            if not (eval_dir / f"{row['mode']}_{row['variant']}.csv").exists()
        ]
        raise ValueError(
            f"Missing episode CSV(s) for distribution plot: {', '.join(missing)}"
        )

    ep_labels, ep_colors, scores, steps = [], [], [], []
    for row, label, ep_path in present_entries:
        with ep_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            missing_cols = [
                c for c in ("score", "steps") if c not in (reader.fieldnames or ())
            ]
            if missing_cols:
                raise ValueError(
                    f"{ep_path.name}: missing columns: {', '.join(missing_cols)}"
                )
            ep_rows = list(reader)

        expected = row["episodes"]
        if len(ep_rows) != expected:
            raise ValueError(
                f"{ep_path.name}: expected {expected} episodes to match summary.csv, "
                f"found {len(ep_rows)}"
            )

        ep_scores = [
            _parse_float(r.get("score"), "score", idx, ep_path.name)
            for idx, r in enumerate(ep_rows, start=2)
        ]
        ep_steps = [
            _parse_int(r.get("steps"), "steps", idx, ep_path.name)
            for idx, r in enumerate(ep_rows, start=2)
        ]
        if any(s < 0 for s in ep_steps):
            raise ValueError(f"{ep_path.name}: 'steps' must not be negative")

        ep_labels.append(label)
        ep_colors.append(SINGLE_COLOR if row["mode"] == "single" else MULTI_COLOR)
        scores.append(ep_scores)
        steps.append(ep_steps)

    fig, axes = plt.subplots(1, 2, figsize=(max(9.0, 2.0 * len(ep_labels) + 4.5), 4.8))
    for ax, (title, ylabel, data, show_zero) in zip(
        axes,
        (
            ("Score Distribution", "Score", scores, True),
            ("Steps Distribution", "Steps", steps, False),
        ),
    ):
        bp = ax.boxplot(
            data,
            patch_artist=True,
            widths=0.48,
            medianprops={"color": "white", "linewidth": 1.6},
            flierprops={
                "marker": "o",
                "markersize": 2.5,
                "alpha": 0.3,
                "markeredgecolor": "none",
                "markerfacecolor": MUTED,
            },
        )
        for patch, color in zip(bp["boxes"], ep_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
            patch.set_edgecolor("#2B2D31")
            patch.set_linewidth(0.8)
        flat = [v for series in data for v in series]
        averages = [mean(series) for series in data]
        deviations = [pstdev(series) for series in data]
        positions = list(range(1, len(data) + 1))
        ax.errorbar(
            positions,
            averages,
            yerr=deviations,
            fmt="D",
            color="#C65102",
            capsize=3,
            markersize=4,
            label="Mean ± SD",
            zorder=3,
        )
        if show_zero:
            y_min = (
                math.floor(
                    min(min(flat), *(m - s for m, s in zip(averages, deviations)))
                    / 1000
                )
                * 1000
            )
            y_max = (
                math.ceil(
                    max(max(flat), *(m + s for m, s in zip(averages, deviations)))
                    / 1000
                )
                * 1000
            )
            ax.set_ylim(y_min, max(y_max, y_min + 1000))
            ax.axhline(0, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
        else:
            upper = max(max(flat), *(m + s for m, s in zip(averages, deviations)))
            ax.set_ylim(0, max(50, _round_up(upper * 1.05, 50)))
        ax.set_xticks(range(1, len(ep_labels) + 1), ep_labels, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.legend(frameon=False, fontsize=8)
        _style_ax(ax)

    fig.suptitle("Per-Episode Distributions", y=0.98, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.915, subtitle, ha="center", va="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return True


EXTENDED_EPISODE_COLS = (
    "seed",
    "outcome",
    "solvable_no_pits",
    "reachable_safe_cells",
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
    *(f"message_type_{message_type.name.lower()}" for message_type in MessageType),
)


def _iqr(values: list[float]) -> float:
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        index = (len(ordered) - 1) * fraction
        lower = math.floor(index)
        upper = math.ceil(index)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)

    return percentile(0.75) - percentile(0.25)


def _distribution_stats(values: list[float]) -> dict[str, float | str]:
    if not values:
        return {"mean": "n/a", "median": "n/a", "std": "n/a", "iqr": "n/a"}
    return {
        "mean": mean(values),
        "median": median(values),
        "std": pstdev(values),
        "iqr": _iqr(values),
    }


def _parse_bool(raw: str | None, col: str, row_num: int, source: str) -> bool:
    value = (raw or "").strip().lower()
    if value in ("true", "1"):
        return True
    if value in ("false", "0"):
        return False
    raise ValueError(f"{source} row {row_num}: invalid boolean for '{col}': {raw!r}")


def _load_extended_episodes(
    rows: list[dict], eval_dir: Path
) -> list[list[dict]] | None:
    paths = [eval_dir / f"{row['mode']}_{row['variant']}.csv" for row in rows]
    if not any(path.exists() for path in paths):
        return None
    if not all(path.exists() for path in paths):
        missing = [path.name for path in paths if not path.exists()]
        raise ValueError(f"Missing episode CSV(s): {', '.join(missing)}")

    headers: list[tuple[str, ...]] = []
    raw_runs: list[list[dict[str, str]]] = []
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            headers.append(tuple(reader.fieldnames or ()))
            raw_runs.append(list(reader))
    if not any(set(header) & set(EXTENDED_EPISODE_COLS) for header in headers):
        return None

    parsed_runs: list[list[dict]] = []
    for row, path, header, raw_rows in zip(rows, paths, headers, raw_runs):
        missing = [col for col in EXTENDED_EPISODE_COLS if col not in header]
        if missing:
            raise ValueError(
                f"{path.name}: missing extended metric columns: {', '.join(missing)}"
            )
        if len(raw_rows) != row["episodes"]:
            raise ValueError(
                f"{path.name}: expected {row['episodes']} episodes, found {len(raw_rows)}"
            )
        if (
            sum(raw.get("outcome") == "Full Wins" for raw in raw_rows)
            != row["full_wins"]
        ):
            raise ValueError(f"{path.name}: Full Wins do not match summary.csv")
        run: list[dict] = []
        for row_num, raw in enumerate(raw_rows, start=2):
            ep: dict = {
                "seed": _parse_int(raw.get("seed"), "seed", row_num, path.name),
                "outcome": (raw.get("outcome") or "").strip(),
                "solvable_no_pits": _parse_bool(
                    raw.get("solvable_no_pits"),
                    "solvable_no_pits",
                    row_num,
                    path.name,
                ),
            }
            for col in EXTENDED_EPISODE_COLS:
                if col in ("seed", "outcome", "solvable_no_pits"):
                    continue
                ep[col] = _parse_int(raw.get(col), col, row_num, path.name)
                if ep[col] < 0:
                    raise ValueError(
                        f"{path.name} row {row_num}: '{col}' must not be negative"
                    )
            ep["score"] = _parse_float(raw.get("score"), "score", row_num, path.name)
            ep["steps"] = _parse_int(raw.get("steps"), "steps", row_num, path.name)
            run.append(ep)
        parsed_runs.append(run)
    return parsed_runs


def _derive_episode_metrics(rows: list[dict], runs: list[list[dict]]) -> list[dict]:
    if len(rows) != len(runs):
        raise ValueError("Each compared run must have one episode CSV")
    seed_sets = []
    for row, run in zip(rows, runs):
        seeds = [ep["seed"] for ep in run]
        if len(seeds) != len(set(seeds)):
            raise ValueError(
                f"{row['mode']}_{row['variant']}: episode seeds must be unique"
            )
        seed_sets.append(set(seeds))
    if seed_sets and any(seeds != seed_sets[0] for seeds in seed_sets[1:]):
        raise ValueError("Episode seeds must match across compared runs")

    full_win_seeds = [
        {ep["seed"] for ep in run if ep["outcome"] == "Full Wins"} for run in runs
    ]
    shared_full_win_seeds = (
        set.intersection(*full_win_seeds) if full_win_seeds else set()
    )
    details: list[dict] = []

    for index, (row, run, win_seeds) in enumerate(zip(rows, runs, full_win_seeds)):
        full_win_steps = [ep["steps"] for ep in run if ep["outcome"] == "Full Wins"]
        paired_steps = [
            ep["steps"] for ep in run if ep["seed"] in shared_full_win_seeds
        ]
        score_stats = _distribution_stats([ep["score"] for ep in run])
        step_stats = _distribution_stats([ep["steps"] for ep in run])
        win_step_stats = _distribution_stats(full_win_steps)
        paired_step_stats = _distribution_stats(paired_steps)
        solvable_seeds = {ep["seed"] for ep in run if ep["solvable_no_pits"]}
        other_win_seeds = set().union(
            *(seeds for i, seeds in enumerate(full_win_seeds) if i != index)
        )
        uniquely_solved = (win_seeds & solvable_seeds) - other_win_seeds
        solvable_count = len(solvable_seeds)
        sum_field = lambda field: sum(ep[field] for ep in run)
        shots = sum_field("shots")
        kills = sum_field("wumpus_kills")
        total_wumpuses = sum_field("initial_wumpuses")
        unique_cells = sum_field("unique_visited")
        reachable_cells = sum_field("reachable_safe_cells")
        actions = sum_field("move_actions")
        message_type_avgs = {
            col: sum_field(col) / len(run)
            for col in EXTENDED_EPISODE_COLS
            if col.startswith("message_type_")
        }
        details.append(
            {
                "mode": row["mode"],
                "variant": row["variant"],
                "episodes": len(run),
                "full_wins": len(win_seeds),
                "solvable_seeds": solvable_count,
                "normalized_win_rate": (
                    len(win_seeds) / solvable_count if solvable_count else 0.0
                ),
                "uniquely_solved_seeds": ",".join(
                    str(seed) for seed in sorted(uniquely_solved)
                ),
                "missed_solvable_seeds": ",".join(
                    str(seed) for seed in sorted(solvable_seeds - win_seeds)
                ),
                "score_mean": score_stats["mean"],
                "score_median": score_stats["median"],
                "score_std": score_stats["std"],
                "score_iqr": score_stats["iqr"],
                "steps_mean": step_stats["mean"],
                "steps_median": step_stats["median"],
                "steps_std": step_stats["std"],
                "steps_iqr": step_stats["iqr"],
                "full_win_steps_mean": win_step_stats["mean"],
                "full_win_steps_median": win_step_stats["median"],
                "full_win_steps_std": win_step_stats["std"],
                "paired_full_win_count": len(paired_steps),
                "paired_full_win_steps_mean": paired_step_stats["mean"],
                "paired_full_win_steps_median": paired_step_stats["median"],
                "paired_full_win_steps_std": paired_step_stats["std"],
                "arrows_per_kill": shots / kills if kills else "n/a",
                "hit_rate": sum_field("hits") / shots if shots else 0.0,
                "wumpus_kill_rate": kills / total_wumpuses if total_wumpuses else 0.0,
                "pit_deaths": sum_field("pit_deaths"),
                "wumpus_deaths": sum_field("wumpus_deaths"),
                "move_actions_per_unique_cell": (
                    actions / unique_cells if unique_cells else 0.0
                ),
                "coverage": unique_cells / reachable_cells if reachable_cells else 0.0,
                "same_step_new_cell_collisions": sum_field(
                    "same_step_new_cell_collisions"
                ),
                "avg_belief_messages": sum_field("belief_messages") / len(run),
                "avg_coord_messages": sum_field("coord_messages") / len(run),
                "avg_agent_dead_messages": sum_field("agent_dead_messages") / len(run),
                **{f"avg_{col}": value for col, value in message_type_avgs.items()},
                "_full_win_steps": full_win_steps,
                "_paired_full_win_steps": paired_steps,
                "_pit_deaths_per_episode": sum_field("pit_deaths") / len(run),
                "_wumpus_deaths_per_episode": sum_field("wumpus_deaths") / len(run),
                "_collisions_per_episode": (
                    sum_field("same_step_new_cell_collisions") / len(run)
                ),
            }
        )
    return details


def _plot_extended_metrics(
    details: list[dict], labels: list[str], subtitle: str, path: Path
) -> None:
    x = list(range(len(details)))
    colors = [SINGLE_COLOR if d["mode"] == "single" else MULTI_COLOR for d in details]
    flierprops = {
        "marker": "o",
        "markersize": 2.5,
        "alpha": 0.3,
        "markeredgecolor": "none",
        "markerfacecolor": MUTED,
    }
    fig, axes = plt.subplots(3, 3, figsize=(max(12, 2.0 * len(details) + 6), 11))

    axes[0, 0].bar(x, [d["normalized_win_rate"] * 100 for d in details], color=colors)
    axes[0, 0].set_title("Normalized Win Rate (%)")
    axes[0, 0].set_ylim(0, 100)

    win_data = [d["_full_win_steps"] for d in details]
    populated = [(i, values) for i, values in enumerate(win_data) if values]
    if populated:
        bp = axes[0, 1].boxplot(
            [values for _, values in populated],
            patch_artist=True,
            medianprops={"color": "white", "linewidth": 1.4},
            flierprops=flierprops,
        )
        for patch, (orig_idx, _) in zip(bp["boxes"], populated):
            patch.set_facecolor(colors[orig_idx])
            patch.set_alpha(0.85)
            patch.set_edgecolor("#2B2D31")
            patch.set_linewidth(0.8)
        means = [mean(values) for _, values in populated]
        deviations = [pstdev(values) for _, values in populated]
        positions = list(range(1, len(populated) + 1))
        axes[0, 1].errorbar(
            positions,
            means,
            yerr=deviations,
            fmt="D",
            color="#C65102",
            capsize=3,
            markersize=4,
            label="Mean ± SD",
            zorder=3,
        )
        axes[0, 1].set_xticks(
            positions,
            [labels[i] for i, _ in populated],
        )
        axes[0, 1].legend(frameon=False, fontsize=8)
    else:
        axes[0, 1].text(0.5, 0.5, "No Full Wins", ha="center", va="center")
        axes[0, 1].set_xticks([])
        axes[0, 1].set_yticks([])
    axes[0, 1].set_title("Steps on Full Wins")
    axes[0, 1].tick_params(axis="x", labelrotation=25, labelsize=8)

    arrows_values = [
        d["arrows_per_kill"] if d["arrows_per_kill"] != "n/a" else 0 for d in details
    ]
    arrows_bars = axes[0, 2].bar(
        x,
        arrows_values,
        color=colors,
    )
    arrows_max = max(arrows_values, default=0)
    axes[0, 2].set_ylim(0, arrows_max * 1.15 if arrows_max > 0 else 1.0)
    na_y = axes[0, 2].get_ylim()[1] * 0.02
    for index, detail in enumerate(details):
        if detail["arrows_per_kill"] == "n/a":
            axes[0, 2].text(
                arrows_bars[index].get_x() + arrows_bars[index].get_width() / 2,
                na_y,
                "n/a",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[0, 2].set_title("Arrows per Wumpus Kill (n/a when no kills)")

    width = 0.36
    axes[1, 0].bar(
        [i - width / 2 for i in x],
        [d["hit_rate"] * 100 for d in details],
        width,
        label="Hit rate",
    )
    axes[1, 0].bar(
        [i + width / 2 for i in x],
        [d["wumpus_kill_rate"] * 100 for d in details],
        width,
        label="Kill rate",
    )
    axes[1, 0].set_title("Combat Rates (%)")
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].bar(
        x,
        [d["_pit_deaths_per_episode"] for d in details],
        width,
        label="Pit",
        color="#C0392B",
    )
    axes[1, 1].bar(
        x,
        [d["_wumpus_deaths_per_episode"] for d in details],
        width,
        bottom=[d["_pit_deaths_per_episode"] for d in details],
        label="Wumpus",
        color="#6C8EAD",
    )
    deaths_max = max(
        (
            d["_pit_deaths_per_episode"] + d["_wumpus_deaths_per_episode"]
            for d in details
        ),
        default=0.0,
    )
    axes[1, 1].set_ylim(0, deaths_max * 1.15 if deaths_max > 0 else 1.0)
    axes[1, 1].set_title("Deaths per Episode")
    axes[1, 1].legend(frameon=False, fontsize=8)

    axes[1, 2].bar(
        [i - width / 2 for i in x],
        [d["move_actions_per_unique_cell"] for d in details],
        width,
        label="Moves / unique cell",
    )
    coverage_ax = axes[1, 2].twinx()
    coverage_ax.bar(
        [i + width / 2 for i in x],
        [d["coverage"] * 100 for d in details],
        width,
        label="Coverage (%)",
        color="#D9822B",
    )
    axes[1, 2].set_ylabel("Moves / Unique Cell")
    coverage_ax.set_ylabel("Coverage (%)")
    moves_max = max((d["move_actions_per_unique_cell"] for d in details), default=0.0)
    cov_max = max((d["coverage"] * 100 for d in details), default=0.0)
    axes[1, 2].set_ylim(0, moves_max * 1.2 if moves_max > 0 else 1.0)
    coverage_ax.set_ylim(0, max(100.0, cov_max * 1.15))
    axes[1, 2].set_title("Exploration Efficiency")
    h1, l1 = axes[1, 2].get_legend_handles_labels()
    h2, l2 = coverage_ax.get_legend_handles_labels()
    coverage_ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")

    axes[2, 0].bar(x, [d["_collisions_per_episode"] for d in details], color=colors)
    axes[2, 0].set_title("New-Cell Collisions / Episode")
    paired_data = [d["_paired_full_win_steps"] for d in details]
    paired_populated = [(i, values) for i, values in enumerate(paired_data) if values]
    if paired_populated:
        bp = axes[2, 1].boxplot(
            [values for _, values in paired_populated],
            patch_artist=True,
            medianprops={"color": "white", "linewidth": 1.4},
            flierprops=flierprops,
        )
        for patch, (orig_idx, _) in zip(bp["boxes"], paired_populated):
            patch.set_facecolor(colors[orig_idx])
            patch.set_alpha(0.85)
            patch.set_edgecolor("#2B2D31")
            patch.set_linewidth(0.8)
        paired_means = [mean(values) for _, values in paired_populated]
        paired_stds = [pstdev(values) for _, values in paired_populated]
        paired_positions = list(range(1, len(paired_populated) + 1))
        axes[2, 1].errorbar(
            paired_positions,
            paired_means,
            yerr=paired_stds,
            fmt="D",
            color="#C65102",
            capsize=3,
            markersize=4,
            label="Mean ± SD",
            zorder=3,
        )
        axes[2, 1].set_xticks(
            paired_positions,
            [labels[i] for i, _ in paired_populated],
        )
        axes[2, 1].legend(frameon=False, fontsize=8)
    else:
        axes[2, 1].text(
            0.5,
            0.5,
            "No paired Full Wins",
            ha="center",
            va="center",
        )
        axes[2, 1].set_xticks([])
        axes[2, 1].set_yticks([])
    axes[2, 1].set_title("Paired Full-Win Steps (mean ± SD)")
    axes[2, 1].tick_params(axis="x", labelrotation=25, labelsize=8)
    axes[2, 2].bar(
        x,
        [d["avg_belief_messages"] for d in details],
        label="Belief",
        color="#6C8EAD",
    )
    axes[2, 2].bar(
        x,
        [d["avg_coord_messages"] for d in details],
        bottom=[d["avg_belief_messages"] for d in details],
        label="Coordination",
        color="#2B7A78",
    )
    axes[2, 2].bar(
        x,
        [d["avg_agent_dead_messages"] for d in details],
        bottom=[d["avg_belief_messages"] + d["avg_coord_messages"] for d in details],
        label="Agent dead",
        color="#D9822B",
    )
    msgs_max = max(
        (
            d["avg_belief_messages"]
            + d["avg_coord_messages"]
            + d["avg_agent_dead_messages"]
            for d in details
        ),
        default=0.0,
    )
    axes[2, 2].set_ylim(0, msgs_max * 1.15 if msgs_max > 0 else 1.0)
    axes[2, 2].set_title("Messages per Episode")
    axes[2, 2].legend(frameon=False, fontsize=8)

    for ax in axes.flat:
        if ax is not axes[0, 1] and ax is not axes[2, 1]:
            ax.set_xticks(x, labels, fontsize=8)
        _style_ax(ax)
    coverage_ax.spines["top"].set_visible(False)
    coverage_ax.spines["left"].set_visible(False)

    fig.suptitle("Extended Evaluation Metrics", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.945, subtitle, ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _plot_message_types(
    details: list[dict], labels: list[str], subtitle: str, path: Path
) -> None:
    types = [
        f"message_type_{message_type.name.lower()}" for message_type in MessageType
    ]
    x = list(range(len(details)))
    bottom = [0.0] * len(details)
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(details) + 4), 5.5))
    palette = plt.get_cmap("tab20").colors
    for index, (col, message_type) in enumerate(zip(types, MessageType)):
        values = [d[f"avg_{col}"] for d in details]
        ax.bar(
            x,
            values,
            bottom=bottom,
            label=message_type.name,
            color=palette[index],
        )
        bottom = [b + v for b, v in zip(bottom, values)]
    y_max = max(bottom, default=0.0)
    ax.set_ylim(0, y_max * 1.15 if y_max > 0 else 1.0)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("Messages per Episode")
    _style_ax(ax)
    ax.legend(
        frameon=False,
        ncol=4,
        fontsize=7.5,
        bbox_to_anchor=(0.5, -0.15),
        loc="upper center",
    )
    fig.suptitle("Message-Type Breakdown", y=0.97, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.91, subtitle, ha="center", va="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.13, 1, 0.87))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _write_detailed_metrics(path: Path, details: list[dict]) -> None:
    rows = [
        {key: value for key, value in row.items() if not key.startswith("_")}
        for row in details
    ]
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _append_metrics_to_summary(path: Path, details: list[dict]) -> None:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        seed_list_fields = {"uniquely_solved_seeds", "missed_solvable_seeds"}
        fields = [
            field
            for field in (reader.fieldnames or ())
            if field not in seed_list_fields
        ]
        summary_rows = list(reader)
    for row in summary_rows:
        for field in seed_list_fields:
            row.pop(field, None)
    metric_rows = [
        {
            key: value
            for key, value in detail.items()
            if not key.startswith("_")
            and key not in ("uniquely_solved_seeds", "missed_solvable_seeds")
        }
        for detail in details
    ]
    metric_fields = list(metric_rows[0]) if metric_rows else []
    fields.extend(field for field in metric_fields if field not in fields)
    for summary_row, metric_row in zip(summary_rows, metric_rows):
        summary_row.update(metric_row)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)


def generate_plots(
    summary_path: Path = REPO_ROOT / "evaluations" / "summary.csv",
    output_dir: Path = REPO_ROOT / "assets",
) -> list[Path]:
    summary_path = Path(summary_path)
    rows = load_summary(summary_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ep_counts = {r["episodes"] for r in rows}
    same_n = len(ep_counts) == 1
    subtitle = (
        f"n = {next(iter(ep_counts))} episodes per configuration"
        if same_n
        else "Episode counts shown per bar"
    )
    labels = [_run_label(r, show_n=not same_n) for r in rows]

    outcomes_path = out_dir / "outcomes_comparison.png"
    metrics_path = out_dir / "key_metrics_comparison.png"
    efficiency_path = out_dir / "efficiency_comparison.png"
    dist_path = out_dir / "distributions_boxplot.png"

    _plot_outcomes(rows, labels, subtitle, outcomes_path)
    _plot_key_metrics(rows, labels, subtitle, metrics_path)
    _plot_efficiency(rows, labels, subtitle, efficiency_path)

    paths = [outcomes_path, metrics_path, efficiency_path]
    if _plot_distributions(rows, labels, summary_path.parent, subtitle, dist_path):
        paths.append(dist_path)
    episode_runs = _load_extended_episodes(rows, summary_path.parent)
    if episode_runs is not None:
        details = _derive_episode_metrics(rows, episode_runs)
        _write_detailed_metrics(summary_path.parent / "detailed_metrics.csv", details)
        _append_metrics_to_summary(summary_path, details)
        extended_path = out_dir / "extended_metrics_comparison.png"
        messages_path = out_dir / "message_types_comparison.png"
        _plot_extended_metrics(details, labels, subtitle, extended_path)
        _plot_message_types(details, labels, subtitle, messages_path)
        paths.extend((extended_path, messages_path))
    return paths


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Plot evaluation results from summary.csv."
    )
    parser.add_argument(
        "--summary", type=Path, default=REPO_ROOT / "evaluations" / "summary.csv"
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "assets")
    args = parser.parse_args(argv)
    try:
        paths = generate_plots(args.summary, args.output_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main_cli()
