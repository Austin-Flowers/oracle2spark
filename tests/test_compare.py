from datetime import date, datetime
from decimal import Decimal

from oracle2spark.compare import difference, is_ordered, same


def test_types_of_numbers_do_not_matter():
    assert same([(Decimal("2.50"), 1)], [(2.5, True)], ordered=True)


def test_rounding_at_six_places_is_forgiven_but_a_second_is_not():
    assert same([(Decimal("31.0936364"),)], [(Decimal("31.093636"),)], ordered=True)
    assert not same([(Decimal(1) / 86400,)], [(0,)], ordered=True)


def test_empty_text_is_not_null():
    assert not same([(None,)], [("",)], ordered=True)


def test_text_is_not_a_number():
    assert not same([("1",)], [(1,)], ordered=True)


def test_a_date_is_its_midnight():
    assert same([(datetime(2024, 1, 31),)], [(date(2024, 1, 31),)], ordered=True)
    assert not same([(datetime(2024, 1, 31, 8),)], [(date(2024, 1, 31),)], ordered=True)


def test_order_counts_only_when_asked_for():
    a, b = [(1,), (None,)], [(None,), (1,)]
    assert same(a, b, ordered=False)
    assert difference(a, b, ordered=True).startswith("same rows, wrong order")


def test_duplicates_count():
    assert not same([(1,), (1,), (2,)], [(1,), (2,), (2,)], ordered=False)
    assert "missing: (1)" in difference([(1,), (1,), (2,)], [(1,), (2,), (2,)], ordered=False)


def test_near_equal_numbers_that_sort_differently_still_match():
    assert same([(1.0000001, "b"), (1.0, "a")], [(1.0, "b"), (1.0000001, "a")], ordered=False)


def test_is_ordered_looks_at_the_outer_query_only():
    assert is_ordered("SELECT a FROM t ORDER BY a")
    assert not is_ordered("SELECT * FROM (SELECT a FROM t ORDER BY a) WHERE b = 1")
    assert not is_ordered("SELECT rank() OVER (ORDER BY a) FROM t")
    assert not is_ordered("SELECT a FROM t ORDER BY a FETCH FIRST 3 ROWS WITH TIES")
