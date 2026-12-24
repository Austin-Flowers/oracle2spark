"""Grading with a real Spark and Oracle's recorded answers. No Oracle needed."""

import pytest

from oracle2spark import bench
from oracle2spark.engines import Spark

TASKS = {t.id: t for t in bench.tasks()}


@pytest.fixture(scope="session")
def spark():
    return Spark(threads=2)


@pytest.mark.parametrize("task", TASKS.values(), ids=TASKS.keys())
def test_reference_translation_agrees_with_oracle(task, spark):
    assert bench.grade(task, task.spark, spark) == bench.Verdict(task.id, "right")


def test_a_quiet_mistake_is_wrong(spark):
    v = bench.grade(
        TASKS["concat-null"], "SELECT customer_id, full_name || ' (' || nickname || ')' FROM customers", spark
    )
    assert v.outcome == "wrong" and "NULL" in v.detail


def test_a_refused_query_is_an_error(spark):
    assert bench.grade(TASKS["connect-by-level"], TASKS["connect-by-level"].oracle, spark).outcome == "error"


def test_wrong_order_is_wrong(spark):
    v = bench.grade(
        TASKS["order-asc-nulls"],
        "SELECT customer_id, credit_limit FROM customers ORDER BY credit_limit DESC, customer_id",
        spark,
    )
    assert v.outcome == "wrong" and "wrong order" in v.detail


def test_every_task_has_answers_on_both_seeds():
    assert all(set(t.expected) == set(bench.SEEDS) for t in TASKS.values())
