"""o2s: check the benchmark, write training pairs, train, evaluate, translate."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from . import bench
from .databases import ALL, BENCH, TRAINING

ROOT = Path(__file__).resolve().parents[2]
SMALL, LARGE, CURRENT = "Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen/Qwen3.5-9B"

# What can be measured. A model that does not fit on a 16 GB card at full size is loaded in 4 bits.
MODELS: dict[str, dict] = {
    "small": {"base": SMALL},
    "small-rules": {"base": SMALL, "rules": True},
    "small-tuned": {"base": SMALL, "adapter": str(ROOT / "models/small")},
    "large": {"base": LARGE, "four_bit": True},
    "large-rules": {"base": LARGE, "four_bit": True, "rules": True},
    "current": {"base": CURRENT, "four_bit": True},
    "current-rules": {"base": CURRENT, "four_bit": True, "rules": True},
}
TRANSLATORS = ["unchanged", "sqlglot", *MODELS]


def translator(name: str, adapter: str | None = None):
    from .translate import Model, unchanged, with_sqlglot

    if name in MODELS:
        return Model(**{**MODELS[name], **({"adapter": adapter} if adapter else {})})
    return {"unchanged": unchanged, "sqlglot": with_sqlglot}[name]


def answers(_: argparse.Namespace) -> int:
    """Ask Oracle for the benchmark's answers and make sure every reference translation gives the same ones."""
    from .compare import difference
    from .engines import Oracle, Spark

    oracle, spark, out, bad = Oracle(), Spark(), {}, 0
    for seed in bench.SEEDS:
        oracle.load(BENCH, seed)
    for t in bench.tasks(with_answers=False):
        out[t.id] = {s: oracle.query(t.oracle, BENCH, s) for s in bench.SEEDS}
        for s in bench.SEEDS:
            if why := difference(out[t.id][s], spark.query(t.spark, BENCH, s), t.ordered):
                bad += 1
                print(f"{t.id}, seed {s}: {why}")
    if bad:
        return 1
    bench.save_answers(out)
    print(f"{len(out)} tasks, all references agree with Oracle")
    return 0


def pairs(a: argparse.Namespace) -> int:
    from .engines import Oracle, Spark
    from .pairs import check, write

    oracle, spark, folder, summary = Oracle(), Spark(), ROOT / "data", {}
    folder.mkdir(exist_ok=True)
    for name, dbs, n, seed in (("train", TRAINING[:-1], a.n, 7), ("dev", TRAINING[-1:], max(a.n // 33, 20), 8)):
        done = check(list(write(dbs, n, seed)), ALL, oracle, spark)
        kept = [x for x, why in done if not why]
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in kept))
        reasons = Counter(
            why if why in ("different answers", "no rows on either seed") else "refused by an engine"
            for _, why in done
            if why
        )
        summary[name] = {"written": n, "kept": len(kept), **reasons}
        print(name, summary[name])
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


def train(a: argparse.Namespace) -> int:
    from .train import train as run

    r = run(
        a.base,
        ROOT / "data",
        Path(a.out),
        epochs=a.epochs,
        rank=a.rank,
        lr=a.lr,
        batch=a.batch,
        accumulate=a.accumulate,
        four_bit=a.four_bit,
        limit=a.limit,
    )
    print({k: v for k, v in r.items() if k != "log"})
    return 0


def evaluate(a: argparse.Namespace) -> int:
    from .engines import Spark

    ts = bench.tasks()
    start = time.time()
    sql = translator(a.translator, a.adapter)([t.oracle for t in ts], BENCH)
    seconds = time.time() - start
    spark = Spark()
    verdicts = [bench.grade(t, q, spark) for t, q in zip(ts, sql, strict=True)]
    count = Counter(v.outcome for v in verdicts)
    name = a.name or a.translator
    out = ROOT / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "translator": name,
                "tasks": len(ts),
                **{k: count[k] for k in ("right", "wrong", "error")},
                "seconds_per_query": round(seconds / len(ts), 2),
                "answers": [
                    {"task": t.id, "outcome": v.outcome, "sql": q, "detail": v.detail}
                    for t, q, v in zip(ts, sql, verdicts, strict=True)
                ],
            },
            indent=1,
        )
    )
    print(f"{name}: {count['right']} right, {count['wrong']} silently wrong, {count['error']} refused, of {len(ts)}")
    return 0


def translate(a: argparse.Namespace) -> int:
    print(translator(a.translator, a.adapter)([a.sql or sys.stdin.read()], ALL[a.db])[0])
    return 0


def report(_: argparse.Namespace) -> int:
    from .report import build

    build(ROOT)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="o2s", description=__doc__)
    sub = ap.add_subparsers(required=True)

    def command(name, fn, text):
        c = sub.add_parser(name, help=text, description=text)
        c.set_defaults(fn=fn)
        return c

    command("answers", answers, "record Oracle's answers and check the reference translations (needs Oracle)")
    command("pairs", pairs, "write and check training pairs (needs Oracle)").add_argument("-n", type=int, default=11000)
    c = command("train", train, "fine-tune a model on the pairs (needs a GPU)")
    c.add_argument("--base", default=SMALL)
    c.add_argument("--out", default=str(ROOT / "models/small"))
    c.add_argument("--epochs", type=float, default=2)
    c.add_argument("--rank", type=int, default=16)
    c.add_argument("--lr", type=float, default=2e-4)
    c.add_argument("--batch", type=int, default=8)
    c.add_argument("--accumulate", type=int, default=2)
    c.add_argument("--four-bit", action="store_true")
    c.add_argument("--limit", type=int, help="use only the first pairs, to see how many are needed")
    c = command("evaluate", evaluate, "translate the benchmark and grade it")
    c.add_argument("translator", choices=TRANSLATORS)
    c.add_argument("--adapter")
    c.add_argument("--name", help="name for the results file")
    c = command("translate", translate, "translate one query, given as an argument or on standard input")
    c.add_argument("sql", nargs="?")
    c.add_argument("--translator", choices=TRANSLATORS, default="small-tuned")
    c.add_argument("--adapter")
    c.add_argument("--db", choices=sorted(ALL), default=BENCH.name, help="whose tables the query is about")
    command("report", report, "turn the results into the README's table and chart")
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
