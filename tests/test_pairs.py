import random

from oracle2spark import bench
from oracle2spark.databases import BENCH, TRAINING, rows
from oracle2spark.pairs import SHAPES, UNSEEN, Writer, p, restyle, write


def test_parts_go_into_both_dialects():
    x = p("NVL({c}, 0)", "coalesce({c}, 0)", c="fine")
    assert p("{x} + 1", x=x) == p("NVL(fine, 0) + 1", "coalesce(fine, 0) + 1")


def test_every_shape_writes_queries_for_every_database():
    for db in TRAINING:
        w = Writer(db, random.Random(1))
        for make, _ in SHAPES.values():
            for _ in range(60):
                pair = make(w)
                assert "{" not in pair.o + pair.s


def test_same_seed_same_pairs():
    assert list(write(TRAINING[:1], 40, 3)) == list(write(TRAINING[:1], 40, 3))


def test_no_pair_uses_the_benchmark_tables():
    ours = {t.name for t in BENCH.tables}
    assert not ours & {t.name for d in TRAINING for t in d.tables}


def test_restyle_leaves_quoted_text_alone():
    rng = random.Random(0)
    for _ in range(50):
        assert "'MON YYYY from X'" in restyle("SELECT TO_CHAR(d, 'MON YYYY from X') FROM t", rng)


def test_left_out_constructs_are_real_tasks():
    assert {t.id for t in bench.tasks()} >= UNSEEN


def test_rows_are_the_same_every_time_and_hold_the_awkward_values():
    a, b = rows(BENCH, 1), rows(BENCH, 1)
    assert a == b != rows(BENCH, 2)
    orders = a["work_orders"]
    assert any(r[6] is None for r in orders) and any(r[4].hour for r in orders) and any(not r[4].hour for r in orders)
