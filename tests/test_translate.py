from oracle2spark.databases import BENCH
from oracle2spark.translate import clean, prompt, with_sqlglot


def test_clean_takes_the_query_out_of_a_fence():
    assert clean("Here it is:\n```sql\nSELECT 1;\n```\nHope it helps") == "SELECT 1"
    assert clean(" SELECT 1 ; ") == "SELECT 1"


def test_prompt_shows_the_tables_and_the_query():
    text = prompt("SELECT 1 FROM dual", BENCH)[1]["content"]
    assert "work_orders(order_id INT" in text and text.endswith("SELECT 1 FROM dual")


def test_sqlglot_survives_a_query_it_cannot_parse():
    good, bad = with_sqlglot(["SELECT NVL(a, 0) FROM t", "SELECT FROM WHERE ((("], BENCH)
    assert "COALESCE" in good.upper() and "could not parse" in bad
