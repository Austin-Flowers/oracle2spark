"""Turn the results into the README's tables and charts, so no number in it is typed by hand."""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import bench

LABELS = {
    "unchanged": "Oracle query, unchanged",
    "sqlglot": "sqlglot 30.4",
    "small": "Qwen2.5-Coder 1.5B",
    "small-rules": "Qwen2.5-Coder 1.5B + rules",
    "large": "Qwen2.5-Coder 7B",
    "large-rules": "Qwen2.5-Coder 7B + rules",
    "current": "Qwen3.5 9B",
    "current-rules": "Qwen3.5 9B + rules",
    "small-tuned": "Qwen2.5-Coder 1.5B, fine-tuned",
}
RIGHT, WRONG, REFUSED, INK, SOFT = "#257de0", "#f47230", "#c9ced6", "#191919", "#666666"


def load(root: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted((root / "results").glob("*.json"))}


def split(result: dict) -> tuple[int, int]:
    """Right answers on constructs the training pairs contain, and on those they leave out."""
    trained = {t.id for t in bench.tasks(with_answers=False) if t.trained}
    good = {a["task"] for a in result["answers"] if a["outcome"] == "right"}
    return len(good & trained), len(good - trained)


def table(results: dict[str, dict]) -> str:
    ts = bench.tasks(with_answers=False)
    seen = sum(t.trained for t in ts)
    lines = [
        f"| Translator | Right, of {len(ts)} | Silently wrong | Refused by Spark | Trained constructs, of {seen} "
        f"| Held-out constructs, of {len(ts) - seen} |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for key, label in LABELS.items():
        if r := results.get(key):
            a, b = split(r)
            bold = "**" if key == "small-tuned" else ""
            cells = [label, r["right"], r["wrong"], r["error"], a, b]
            lines.append("| " + " | ".join(f"{bold}{c}{bold}" for c in cells) + " |")
    return "\n".join(lines)


def _axes(width: float, height: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT})
    fig, ax = plt.subplots(figsize=(width, height), dpi=200)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, colors=SOFT)
    return fig, ax


def bars(results: dict[str, dict], out: Path) -> None:
    keys = [k for k in LABELS if k in results][::-1]
    fig, ax = _axes(9.2, 0.5 * len(keys) + 1.3)
    for y, k in enumerate(keys):
        left = 0
        for part, color, ink in (("right", RIGHT, "white"), ("wrong", WRONG, INK), ("error", REFUSED, INK)):
            n = results[k][part]
            ax.barh(y, n, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5)
            if n >= 4:
                ax.text(left + n / 2, y, str(n), ha="center", va="center", color=ink, fontsize=10.5)
            left += n
    ax.set_yticks(range(len(keys)), [LABELS[k] for k in keys], color=INK)
    ax.set_xticks([])
    ax.margins(x=0, y=0.02)
    handles = [
        (RIGHT, "same rows as Oracle"),
        (WRONG, "runs, but the rows differ"),
        (REFUSED, "Spark refuses the query"),
    ]
    ax.legend(
        [_patch(c) for c, _ in handles],
        [t for _, t in handles],
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=3,
        frameon=False,
        handlelength=1,
        handleheight=1,
        columnspacing=1.6,
    )
    fig.savefig(out, bbox_inches="tight", facecolor="white")


def _patch(color: str):
    from matplotlib.patches import Patch

    return Patch(color=color)


def curve(results: dict[str, dict], root: Path, out: Path) -> bool:
    points = [(0, *split(results["small"]))] if "small" in results else []
    for k, r in results.items():
        if m := re.fullmatch(r"small-tuned(?:-(\d+))?", k):
            n = int(m[1]) if m[1] else json.loads((root / "results/training-small.json").read_text())["pairs"]
            points.append((n, *split(r)))
    points.sort()
    if len(points) < 3:
        return False
    ts = bench.tasks(with_answers=False)
    seen = sum(t.trained for t in ts)
    fig, ax = _axes(7.6, 3.6)
    x = range(len(points))
    for i, (total, color, label) in enumerate(
        ((seen, RIGHT, "constructs in the training pairs"), (len(ts) - seen, WRONG, "constructs left out"))
    ):
        y = [100 * p[i + 1] / total for p in points]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(len(points) - 1 + 0.12, y[-1], label, va="center", color=INK, fontsize=10.5)
        for xi, yi, p in zip(x, y, points, strict=True):
            ax.annotate(
                f"{p[i + 1]}/{total}",
                (xi, yi),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=SOFT,
            )
    ax.set_xticks(list(x), [f"{p[0]:,}" for p in points])
    ax.set_xlabel("training pairs")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    return True


def build(root: Path) -> None:
    results = load(root)
    results = {k: r for k, r in results.items() if "answers" in r}
    (root / "docs").mkdir(exist_ok=True)
    bars(results, root / "docs/results.png")
    curve(results, root, root / "docs/learning-curve.png")
    readme = root / "README.md"
    text = readme.read_text()
    new = f"<!-- results -->\n{table(results)}\n<!-- /results -->"
    readme.write_text(re.sub(r"<!-- results -->.*?<!-- /results -->", lambda _: new, text, flags=re.S))
    print(table(results))
