"""Generate evaluation comparison charts in assets/ from evaluations/ CSVs."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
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
        if show_zero:
            y_min = math.floor(min(flat) / 1000) * 1000
            y_max = math.ceil(max(flat) / 1000) * 1000
            ax.set_ylim(y_min, max(y_max, y_min + 1000))
            ax.axhline(0, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
        else:
            ax.set_ylim(0, max(50, _round_up(max(flat) * 1.05, 50)))
        ax.set_xticks(range(1, len(ep_labels) + 1), ep_labels, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        _style_ax(ax)

    fig.suptitle("Per-Episode Distributions", y=0.98, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.915, subtitle, ha="center", va="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return True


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
