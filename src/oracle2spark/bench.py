"""The benchmark: hand-written Oracle queries, each with a reference translation and Oracle's answers on two seeds."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import yaml

from .compare import difference, is_ordered, same
from .databases import BENCH
from .engines import QueryError, Spark
from .pairs import UNSEEN

FOLDER = Path(__file__).resolve().parent / "benchmark"
SEEDS = (1, 2)


@dataclass(frozen=True)
class Task:
    id: str
    topic: str
    trap: str
    oracle: str
    spark: str
    ordered: bool
    trained: bool  # do the training pairs contain this construct?
    expected: dict[int, list[tuple]] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class Verdict:
    task: str
    outcome: str  # right, wrong (it ran and the answer differs) or error (Spark refused it)
    detail: str = ""


def _encode(v):
    if isinstance(v, datetime):
        return {"t": v.isoformat()}
    if isinstance(v, Decimal):
        return {"n": str(v)}
    return v


def _decode(v):
    if isinstance(v, dict):
        return datetime.fromisoformat(v["t"]) if "t" in v else Decimal(v["n"])
    return v


def save_answers(answers: dict[str, dict[int, list[tuple]]], path: Path = FOLDER / "answers.json") -> None:
    def pack(rows: list[tuple]) -> list[list]:
        return [[_encode(v) for v in r] for r in rows]

    lines = [
        f"{json.dumps(task)}: {json.dumps({seed: pack(rows) for seed, rows in by_seed.items()}, separators=(',', ':'))}"
        for task, by_seed in answers.items()
    ]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")


def tasks(with_answers: bool = True) -> list[Task]:
    raw = yaml.safe_load((FOLDER / "tasks.yaml").read_text())
    answers = json.loads((FOLDER / "answers.json").read_text()) if with_answers else {}
    out = []
    for t in raw:
        exp = {int(s): [tuple(_decode(v) for v in r) for r in rs] for s, rs in answers.get(t["id"], {}).items()}
        out.append(
            Task(
                t["id"],
                t["topic"],
                t["trap"],
                t["oracle"].strip(),
                t["spark"].strip(),
                is_ordered(t["oracle"]),
                t["id"] not in UNSEEN,
                exp,
            )
        )
    return out


def grade(task: Task, sql: str, spark: Spark) -> Verdict:
    """Run a translation on both seeds against Oracle's recorded answers."""
    for seed in SEEDS:
        try:
            got = spark.query(sql, BENCH, seed)
        except QueryError as ex:
            return Verdict(task.id, "error", str(ex))
        if not same(task.expected[seed], got, task.ordered):
            return Verdict(task.id, "wrong", difference(task.expected[seed], got, task.ordered))
    return Verdict(task.id, "right")
