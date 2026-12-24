"""Training pairs: Oracle queries with their Spark translation, written side by side by small templates.

A template never decides that a pair is right. `check()` runs both halves on both seeds and keeps the pairs whose answers match,
so a mistake in a template costs a pair, not a wrong lesson. The tables come from the five training databases; the benchmark's
database is never used here.

Some constructs the benchmark asks for are left out on purpose (`UNSEEN`). They show whether a model learned to translate or
only learned these templates.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .compare import is_ordered, same
from .databases import Column, Database, Table
from .engines import Oracle, QueryError, Spark

UNSEEN = frozenset(
    [
        "last-day-time",
        "next-day",
        "seconds-of-day",
        "mod-zero",
        "regexp-substr-nth",
        "regexp-posix",
        "connect-by-root",
        "connect-by-leaf",
        "rownum-page",
        "unpivot-costs",
        "fiscal-year",
        "ntile-percent",
        "width-bucket",
        "like-escape",
        "round-date",
        "range-interval",
        "multi-column-in",
        "with-chain",
    ]
)


@dataclass(frozen=True)
class P:
    """One piece of SQL in both dialects."""

    o: str
    s: str


def p(oracle: str, spark: str | None = None, **parts: P | str | int) -> P:
    """Fill the same named parts into both dialects."""

    def side(text: str, attr: str) -> str:
        return text.format(**{k: getattr(v, attr) if isinstance(v, P) else v for k, v in parts.items()})

    return P(side(oracle, "o"), side(oracle if spark is None else spark, "s"))


def join(sep: str, ps: list[P]) -> P:
    return P(sep.join(x.o for x in ps), sep.join(x.s for x in ps))


class Writer:
    """Random choices over one database. All five have the same three roles: people, events, and a tree of staff."""

    def __init__(self, db: Database, rng: random.Random) -> None:
        self.db, self.r = db, rng
        self.people, self.events, self.staff = db.tables

    # ---- picking -----------------------------------------------------------------------------------------------------

    def col(self, t: Table, *kinds: str, a: str = "") -> P:
        cols = [c for c in t.columns if c.type in kinds or c.kind.split(":")[0] in kinds]
        c = self.r.choice(cols)
        return p((a and a + ".") + c.name)

    def key(self, t: Table, a: str = "") -> P:
        return p((a and a + ".") + t.columns[0].name)

    def cat(self, t: Table) -> tuple[Column, list[str]]:
        c = self.r.choice([c for c in t.columns if c.kind.startswith("cat:")])
        return c, c.kind[4:].split(",")

    def table(self) -> Table:
        return self.r.choice(self.db.tables)

    def name(self, *options: str) -> str:
        return self.r.choice(options)

    @property
    def fk(self) -> P:
        return p(next(c.name for c in self.events.columns if c.kind.startswith("fk:")))

    # ---- expressions -------------------------------------------------------------------------------------------------

    def text(self, t: Table, a: str = "") -> P:
        r, x = self.r, self.col(t, "text", a=a)
        n = r.randint(1, 5)
        match r.randint(0, 17):
            case 0 | 1 | 2:
                y, sep = self.col(t, "text", a=a), r.choice([" - ", " (", ", ", "/", ": ", " "])
                if sep == " (":
                    return p(
                        "{x} || ' (' || {y} || ')'", "concat(coalesce({x}, ''), ' (', coalesce({y}, ''), ')')", x=x, y=y
                    )
                return p(
                    "{x} || '{sep}' || {y}", "concat(coalesce({x}, ''), '{sep}', coalesce({y}, ''))", x=x, y=y, sep=sep
                )
            case 3:
                y = self.col(t, "text", a=a)
                return p("{x} || {y}", "nullif(concat(coalesce({x}, ''), coalesce({y}, '')), '')", x=x, y=y)
            case 4:
                w = r.choice(["#", "No. ", "id-"])
                return p(
                    "'{w}' || {k}",
                    "concat('{w}', coalesce(cast({k} AS STRING), ''))",
                    k=self.col(t, "id", "int", a=a),
                    w=w,
                )
            case 5:
                return p(
                    "INITCAP(LOWER({x}))",
                    "array_join(transform(regexp_extract_all(lower({x}), '([a-z0-9]+|[^a-z0-9]+)', 1), "
                    "w -> concat(upper(substr(w, 1, 1)), substr(w, 2))), '')",
                    x=x,
                )
            case 6:
                return p("SUBSTR({x}, {n}, {m})", "nullif(substr({x}, {n}, {m}), '')", x=x, n=r.randint(0, 6), m=n)
            case 7:
                return p("SUBSTR({x}, -{n})", "CASE WHEN length({x}) >= {n} THEN substr({x}, -{n}) END", x=x, n=n)
            case 8:
                c, vals = self.cat(t)
                v, cc = r.choice(vals), p((a and a + ".") + c.name)
                return p("REPLACE({c}, '{v}')", "nullif(replace({c}, '{v}', ''), '')", c=cc, v=v)
            case 9:
                c, vals = self.cat(t)
                v, w = r.sample(vals, 2)
                cc = p((a and a + ".") + c.name)
                return p("DECODE({c}, '{v}', 'a', '{w}', 'b', NULL, 'none', 'other')", c=cc, v=v, w=w)
            case 10:
                return p("NVL({x}, '{d}')", "coalesce({x}, '{d}')", x=x, d=r.choice(["none", "n/a", "unknown", "-"]))
            case 11:
                return p(
                    "REGEXP_REPLACE({x}, '{pat}', '{w}')",
                    "nullif(regexp_replace({x}, '{pat}', '{w}'), '')",
                    x=x,
                    pat=r.choice(["[0-9]+", "[aeiou]", "[^A-Za-z ]", " +"]),
                    w=r.choice(["", "_", "*"]),
                )
            case 12:
                return p("UPPER(TRIM({x}))", "nullif(upper(trim({x})), '')", x=x)
            case 13:
                return p("LPAD({k}, {n}, '0')", "lpad(cast({k} AS STRING), {n}, '0')", k=self.key(t, a), n=n + 3)
            case 14:
                return p("NVL2({x}, 'yes', 'no')", "CASE WHEN {x} IS NOT NULL THEN 'yes' ELSE 'no' END", x=x)
            case 15:
                return p("SUBSTR({x}, 1, INSTR({x}, ' ') - 1)", "nullif(substr({x}, 1, instr({x}, ' ') - 1), '')", x=x)
            case 16:
                return p("TRANSLATE({x}, 'ae ', '43')", "nullif(translate({x}, 'ae ', '43'), '')", x=x)
            case _:
                return self.stamp(t, a)

    def stamp(self, t: Table, a: str = "") -> P:
        """TO_CHAR on a date."""
        d = self.col(t, "date", a=a)
        o, s = self.r.choice(
            [
                ("TO_CHAR({d}, 'YYYY-MM-DD')", "date_format({d}, 'yyyy-MM-dd')"),
                ("TO_CHAR({d}, 'YYYY-MM')", "date_format({d}, 'yyyy-MM')"),
                ("TO_CHAR({d}, 'YYYYMMDD')", "date_format({d}, 'yyyyMMdd')"),
                ("TO_CHAR({d}, 'YYYY')", "date_format({d}, 'yyyy')"),
                ("TO_CHAR({d}, 'HH24:MI:SS')", "date_format({d}, 'HH:mm:ss')"),
                ("TO_CHAR({d}, 'HH24:MI')", "date_format({d}, 'HH:mm')"),
                ("TO_CHAR({d}, 'YYYY-MM-DD HH24:MI:SS')", "date_format({d}, 'yyyy-MM-dd HH:mm:ss')"),
                ("TO_CHAR({d}, 'DD/MM/YYYY HH24:MI')", "date_format({d}, 'dd/MM/yyyy HH:mm')"),
                ("TO_CHAR({d}, 'MM/DD/YYYY HH:MI AM')", "date_format({d}, 'MM/dd/yyyy hh:mm a')"),
                ("TO_CHAR({d}, 'DD-MON-YYYY')", "upper(date_format({d}, 'dd-MMM-yyyy'))"),
                ("TO_CHAR({d}, 'MON')", "upper(date_format({d}, 'MMM'))"),
                ("TO_CHAR({d}, 'DD-Mon-RR')", "date_format({d}, 'dd-MMM-yy')"),
                ("TO_CHAR({d}, 'MON YYYY')", "upper(date_format({d}, 'MMM yyyy'))"),
                ("TO_CHAR({d}, 'DY')", "upper(date_format({d}, 'E'))"),
                ("TO_CHAR({d}, 'Dy DD')", "date_format({d}, 'E dd')"),
                ("TO_CHAR({d}, 'D')", "cast(dayofweek({d}) AS STRING)"),
                ("TO_CHAR({d}, 'DDD')", "lpad(cast(dayofyear({d}) AS STRING), 3, '0')"),
                ("TO_CHAR({d}, 'Q')", "cast(quarter({d}) AS STRING)"),
                ("TO_CHAR({d}, 'YYYY\"Q\"Q')", "concat(year({d}), 'Q', quarter({d}))"),
                ("TO_CHAR({d}, 'FMMonth DD, YYYY')", "date_format({d}, 'MMMM d, yyyy')"),
                ("TO_CHAR({d}, 'FMDay')", "date_format({d}, 'EEEE')"),
                ("TO_CHAR({d}, 'Month')", "rpad(date_format({d}, 'MMMM'), 9, ' ')"),
                ("TO_CHAR({d}, 'FMMONTH YYYY')", "upper(date_format({d}, 'MMMM yyyy'))"),
            ]
        )
        return p(o, s, d=d)

    def number(self, t: Table, a: str = "") -> P:
        r = self.r
        x, y = self.col(t, "dec", a=a), self.col(t, "dec", a=a)
        n = r.randint(1, 9)
        match r.randint(0, 19):
            case 0 | 1:
                return p(
                    "{f}({x}, {y})",
                    "CASE WHEN {x} IS NOT NULL AND {y} IS NOT NULL THEN {g}({x}, {y}) END",
                    x=x,
                    y=y,
                    **self._extreme(),
                )
            case 2:
                f = self._extreme()
                return p("{f}({x}, {n})", "CASE WHEN {x} IS NOT NULL THEN {g}({x}, {n}) END", x=x, n=n * 25, **f)
            case 3:
                return p(
                    "{f}(NVL({x}, 0), NVL({y}, 0))",
                    "{g}(coalesce({x}, 0), coalesce({y}, 0))",
                    x=x,
                    y=y,
                    **self._extreme(),
                )
            case 4:
                return p("NVL({x}, 0) + NVL({y}, 0)", "coalesce({x}, 0) + coalesce({y}, 0)", x=x, y=y)
            case 5:
                return p("NVL({x}, {y})", "coalesce({x}, {y})", x=x, y=y)
            case 6:
                return p(
                    "ROUND({x} * {m}, {d})",
                    "round({x} * {m}, {d})",
                    x=x,
                    m=r.choice(["1.15", "0.0725", "2.5"]),
                    d=r.randint(0, 2),
                )
            case 7:
                return p("TRUNC({x})", "cast({x} AS BIGINT)", x=x)
            case 8:
                d = r.choice([1, 2])
                e = 10**d
                return p("TRUNC({x} / 7, {d})", "sign({x}) * floor(abs({x} / 7) * {e}) / {e}", x=x, d=d, e=e)
            case 9:
                return p("ROUND({x} / NULLIF({y}, 0), 3)", "round({x} / nullif({y}, 0), 3)", x=x, y=y)
            case 10:
                return p("MOD({k}, {n})", "mod({k}, {n})", k=self.key(t, a), n=n + 1)
            case 11:
                return p("LENGTH({c})", "length(nullif({c}, ''))", c=self.col(t, "text", a=a))
            case 12:
                return p(
                    "INSTR({c}, '{ch}'{more})",
                    c=self.col(t, "text", a=a),
                    ch=r.choice(["a", " ", "e", "o"]),
                    more=r.choice(["", ", 1, 2", ", 3"]),
                )
            case 13 | 14:
                return self.gap(t, a)
            case 15:
                return p(
                    "EXTRACT({u} FROM {d})",
                    "{v}({d})",
                    d=self.col(t, "date", a=a),
                    **r.choice([dict(u="YEAR", v="year"), dict(u="MONTH", v="month"), dict(u="DAY", v="day")]),
                )
            case 16:
                return p(
                    "TO_NUMBER(TO_CHAR({d}, '{f}'))",
                    "{g}({d})",
                    d=self.col(t, "date", a=a),
                    **r.choice(
                        [
                            dict(f="YYYY", g="year"),
                            dict(f="MM", g="month"),
                            dict(f="HH24", g="hour"),
                            dict(f="MI", g="minute"),
                            dict(f="D", g="dayofweek"),
                        ]
                    ),
                )
            case 17:
                c, vals = self.cat(t)
                return p("DECODE({c}, '{v}', {x}, 0)", c=(a and a + ".") + c.name, v=r.choice(vals), x=x)
            case 18:
                return p(
                    "REGEXP_COUNT({c}, '{pat}')",
                    "regexp_count({c}, '{pat}')",
                    c=self.col(t, "text", a=a),
                    pat=r.choice(["[aeiou]", "[0-9]", "a", "[A-Z]"]),
                )
            case _:
                return p("CASE WHEN {x} > {n} THEN {x} - {n} ELSE 0 END", x=x, n=n * 10)

    def _extreme(self) -> dict[str, str]:
        f = self.r.choice(["GREATEST", "LEAST"])
        return dict(f=f, g=f.lower())

    def gap(self, t: Table, a: str = "") -> P:
        """The difference between two dates, in days unless multiplied."""
        d = [c for c in t.columns if c.type == "date"]
        pre = a and a + "."
        if len(d) > 1 and self.r.random() < 0.75:
            x, y = p(pre + d[1].name), p(pre + d[0].name)
        else:
            day = self.r.choice(["2024-06-30", "2025-01-01", "2025-06-15"])
            x, y = P(f"DATE '{day}'", f"TIMESTAMP_NTZ '{day} 00:00:00'"), p(pre + d[0].name)
        o, s = self.r.choice(
            [
                ("{x} - {y}", "timestampdiff(SECOND, {y}, {x}) / 86400"),
                ("ROUND({x} - {y}, 2)", "round(timestampdiff(SECOND, {y}, {x}) / 86400, 2)"),
                ("({x} - {y}) * 24", "timestampdiff(SECOND, {y}, {x}) / 3600"),
                ("ROUND(({x} - {y}) * 24, 1)", "round(timestampdiff(SECOND, {y}, {x}) / 3600, 1)"),
                ("ROUND(({x} - {y}) * 24 * 60)", "round(timestampdiff(SECOND, {y}, {x}) / 60)"),
                ("ROUND(({x} - {y}) * 1440, 1)", "round(timestampdiff(SECOND, {y}, {x}) / 60, 1)"),
                ("TRUNC({x}) - TRUNC({y})", "datediff({x}, {y})"),
                ("TRUNC({x} - {y})", "cast(timestampdiff(SECOND, {y}, {x}) / 86400 AS BIGINT)"),
                ("ROUND(MONTHS_BETWEEN({x}, {y}), 2)", "round(months_between({x}, {y}), 2)"),
                ("FLOOR(MONTHS_BETWEEN({x}, {y}) / 12)", "floor(months_between({x}, {y}) / 12)"),
            ]
        )
        return p(o, s, x=x, y=y)

    def date(self, t: Table, a: str = "") -> P:
        r, d = self.r, self.col(t, "date", a=a)
        n = r.randint(1, 12)
        match r.randint(0, 11):
            case 0 | 1 | 2:
                o, s = r.choice(
                    [
                        (None, "DAY"),
                        ("MM", "MONTH"),
                        ("MONTH", "MONTH"),
                        ("YYYY", "YEAR"),
                        ("YEAR", "YEAR"),
                        ("Q", "QUARTER"),
                        ("IW", "WEEK"),
                        ("HH24", "HOUR"),
                        ("HH", "HOUR"),
                        ("MI", "MINUTE"),
                    ]
                )
                return p("TRUNC({d}" + (f", '{o}')" if o else ")"), "date_trunc('" + s + "', {d})", d=d)
            case 3 | 4:
                sg = r.choice("+-")
                return p("{d} {sg} {n}", "{d} {sg} INTERVAL {n} DAY", d=d, sg=sg, n=n)
            case 5:
                return p("{d} + {n}/24", "{d} + INTERVAL {n} HOUR", d=d, n=n)
            case 6:
                return p("{d} + {n}/1440", "{d} + INTERVAL {n} MINUTE", d=d, n=n * 5)
            case 7 | 8:
                m = r.choice([n, -n])
                return p(
                    "ADD_MONTHS(TRUNC({d}), {m})",
                    "CASE WHEN to_date({d}) = last_day({d}) THEN last_day(add_months({d}, {m})) ELSE add_months({d}, {m}) END",
                    d=d,
                    m=m,
                )
            case 9:
                return p("LAST_DAY(TRUNC({d}))", "last_day({d})", d=d)
            case 10:
                return p("{d} + INTERVAL '{n}' {u}", d=d, n=n, u=r.choice(["DAY", "HOUR", "MINUTE"]))
            case _:
                return p("NVL({d}, DATE '2099-12-31')", "coalesce({d}, TIMESTAMP_NTZ '2099-12-31 00:00:00')", d=d)

    def any(self, t: Table, a: str = "") -> P:
        return self.r.choice([self.text, self.number, self.date])(t, a)

    def where(self, t: Table, a: str = "") -> P:
        r = self.r
        c, vals = self.cat(t)
        cc, d, x = (a and a + ".") + c.name, self.col(t, "date", a=a), self.col(t, "dec", a=a)
        day = f"{r.choice([2023, 2024])}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"
        ts = f"TIMESTAMP_NTZ '{day} 00:00:00'"
        match r.randint(0, 16):
            case 0 | 1:
                return p("{c} = '{v}'", c=cc, v=r.choice(vals))
            case 2:
                return p("{c} <> '{v}'", c=cc, v=r.choice(vals))
            case 3:
                return p("{x} IS {n}NULL", x=self.r.choice([x, d, self.col(t, "text", a=a)]), n=r.choice(["", "NOT "]))
            case 4:
                return p("{x} > {n}", x=x, n=r.randint(1, 30) * 10)
            case 5 | 6:
                return p("{d} >= DATE '{day}'", "{d} >= {ts}", d=d, day=day, ts=ts)
            case 7:
                return p("{d} < TO_DATE('{day}', 'YYYY-MM-DD')", "{d} < {ts}", d=d, day=day, ts=ts)
            case 8:
                y, m, dd = day.split("-")
                return p("{d} >= TO_DATE('{x}', 'DD/MM/YYYY')", "{d} >= {ts}", d=d, x=f"{dd}/{m}/{y}", ts=ts)
            case 9:
                return p(
                    "TRUNC({d}) = DATE '{day}'",
                    "to_date({d}) = DATE '{day}'",
                    d=d,
                    day=r.choice(["2024-01-31", "2024-02-29", "2024-12-31"]),
                )
            case 10:
                return p(
                    "TRUNC({d}, 'MM') = DATE '{day}'",
                    "date_trunc('MONTH', {d}) = TIMESTAMP_NTZ '{day} 00:00:00'",
                    d=d,
                    day=f"2024-{r.randint(1, 12):02d}-01",
                )
            case 11:
                return p(
                    "{d} BETWEEN DATE '2024-01-01' AND DATE '{day}'",
                    "{d} BETWEEN TIMESTAMP_NTZ '2024-01-01 00:00:00' AND TIMESTAMP_NTZ '{day} 00:00:00'",
                    d=d,
                    day=r.choice(["2024-06-30", "2024-12-31", "2024-04-30"]),
                )
            case 12:
                return p("LNNVL({x} > {n})", "NOT coalesce({x} > {n}, false)", x=x, n=r.randint(1, 30) * 10)
            case 13:
                return p(
                    "REGEXP_LIKE({y}, '{pat}'{i})",
                    "{y} RLIKE '{j}{pat}'",
                    y=self.col(t, "text", a=a),
                    pat=r.choice(["^[A-M]", "e$", "o.*n", "^(ana|rosa|gate)"]),
                    **r.choice([dict(i="", j=""), dict(i=", 'i'", j="(?i)")]),
                )
            case 14:
                return p("{y} LIKE '{pat}'", y=self.col(t, "text", a=a), pat=r.choice(["A%", "%e%", "%n", "_o%"]))
            case 15:
                y = self.col(t, "text", a=a)
                return p("NVL({y}, '') IS NULL", "coalesce({y}, '') = ''", y=y)
            case _:
                n = r.choice([30, 90, 180])
                return p(
                    "{d} > DATE '2025-01-01' - {n}",
                    "{d} > TIMESTAMP_NTZ '2025-01-01 00:00:00' - INTERVAL {n} DAY",
                    d=d,
                    n=n,
                )

    def agg(self, t: Table) -> P:
        r, x = self.r, self.col(t, "dec")
        c, vals = self.cat(t)
        v, k = r.choice(vals), self.key(t)
        match r.randint(0, 14):
            case 0 | 1:
                return p("COUNT(*)")
            case 2:
                return p("{f}({x})", f=r.choice(["SUM", "MIN", "MAX", "COUNT"]), x=x)
            case 3:
                return p("ROUND(AVG({x}), 2)", "round(avg({x}), 2)", x=x)
            case 4:
                return p("SUM(NVL({x}, 0))", "SUM(coalesce({x}, 0))", x=x)
            case 5:
                return p("SUM(DECODE({c}, '{v}', 1, 0))", "SUM(CASE WHEN {c} = '{v}' THEN 1 ELSE 0 END)", c=c.name, v=v)
            case 6:
                return p(
                    "SUM(NVL2({y}, 1, 0))",
                    "SUM(CASE WHEN {y} IS NOT NULL THEN 1 ELSE 0 END)",
                    y=self.col(t, "date", "text"),
                )
            case 7:
                return p("MEDIAN({x})", "median({x})", x=x)
            case 8:
                return p("COUNT(DISTINCT {y})", y=self.col(t, "text", "int"))
            case 9:
                return p("ROUND(AVG({g}), 2)", "round(avg({g}), 2)", g=self.gap(t))
            case 10:
                y = self.col(t, "text")
                sep = r.choice([", ", ";", "|", " / "])
                return p(
                    "LISTAGG({y}, '{sep}') WITHIN GROUP (ORDER BY {k})",
                    "nullif(array_join(transform(array_sort(collect_list(CASE WHEN {y} IS NOT NULL "
                    "THEN struct({k}, {y}) END)), x -> x.{y}), '{sep}'), '')",
                    y=y,
                    k=k,
                    sep=sep,
                )
            case 11:
                sep = r.choice([", ", ";", "|"])
                return p(
                    "LISTAGG(DISTINCT {c}, '{sep}') WITHIN GROUP (ORDER BY {c})",
                    "nullif(array_join(array_sort(collect_set({c})), '{sep}'), '')",
                    c=c.name,
                    sep=sep,
                )
            case 12:
                return p(
                    "ROUND(100 * SUM(CASE WHEN {c} = '{v}' THEN 1 ELSE 0 END) / COUNT(*), 1)",
                    "round(100 * SUM(CASE WHEN {c} = '{v}' THEN 1 ELSE 0 END) / COUNT(*), 1)",
                    c=c.name,
                    v=v,
                )
            case 13:
                return p("{f}({d})", f=r.choice(["MIN", "MAX"]), d=self.col(t, "date"))
            case _:
                return p("NVL(SUM({x}), 0)", "coalesce(SUM({x}), 0)", x=x)

    # ---- whole queries -----------------------------------------------------------------------------------------------

    def order(self, t: Table, a: str = "") -> P:
        """An ORDER BY with a tie-breaker, and with Oracle's place for nulls spelled out."""
        x, k = self.col(t, "dec", "date", "text", a=a), self.key(t, a)
        o, s = self.r.choice(
            [
                ("", " NULLS LAST"),
                (" ASC", " ASC NULLS LAST"),
                (" DESC", " DESC NULLS FIRST"),
                (" DESC", " DESC NULLS FIRST"),
                (" DESC NULLS LAST", " DESC NULLS LAST"),
                (" NULLS FIRST", " NULLS FIRST"),
            ]
        )
        return p("ORDER BY {x}" + o + ", {k}", "ORDER BY {x}" + s + ", {k}", x=x, k=k)

    def _filter(self, t: Table, chance: float = 0.4) -> P:
        if self.r.random() > chance:
            return P("", "")
        ws = [self.where(t) for _ in range(self.r.choice([1, 1, 2]))]
        return p(" WHERE {w}", w=join(" AND ", ws))

    def project(self) -> P:
        t = self.table()
        items = [self.key(t)] + [
            p("{e} AS {n}", e=self.any(t), n=n)
            for n in self.r.sample(["a", "b", "label", "val", "info", "x1"], self.r.randint(1, 3))
        ]
        tail = p(" {o}", o=self.order(t)) if self.r.random() < 0.35 else P("", "")
        return p("SELECT {i} FROM {t}{w}{e}", i=join(", ", items), t=t.name, w=self._filter(t), e=tail)

    def group(self) -> P:
        t, r = self.table(), self.r
        c, _ = self.cat(t)
        g = r.choice(
            [
                p(c.name),
                p(c.name),
                self.stamp(t),
                p("TRUNC({d}, 'MM')", "date_trunc('MONTH', {d})", d=self.col(t, "date")),
                p("NVL({c}, 'none')", "coalesce({c}, 'none')", c=c.name),
                p("EXTRACT(YEAR FROM {d})", "year({d})", d=self.col(t, "date")),
            ]
        )
        aggs = [
            p("{a} AS {n}", a=self.agg(t), n=n) for n in r.sample(["n", "total", "m1", "m2", "score"], r.randint(1, 3))
        ]
        q = p(
            "SELECT {g} AS grp, {a} FROM {t}{w} GROUP BY {g}",
            "SELECT {g} AS grp, {a} FROM {t}{w} GROUP BY {g}",
            g=g,
            a=join(", ", aggs),
            t=t.name,
            w=self._filter(t),
        )
        if r.random() < 0.2:
            q = p("{q} HAVING COUNT(*) > {n}", q=q, n=r.randint(1, 8))
        if r.random() < 0.3:
            q = p("{q} ORDER BY grp", "{q} ORDER BY grp NULLS LAST", q=q)
        return q

    def outer(self) -> P:
        """The (+) join: plain, with a filter on the outer side, as an anti-join, and through a chain."""
        r, pe, ev = self.r, self.people, self.events
        k, fk = self.key(pe, "a"), p("b.{f}", f=self.fk)
        side = r.choice([p("{k} = {fk}(+)", "{k} = {fk}", k=k, fk=fk), p("{fk}(+) = {k}", "{fk} = {k}", k=k, fk=fk)])
        cols = join(", ", [k, self.key(ev, "b")])
        c, vals = self.cat(ev)
        v = r.choice(vals)
        parent = next(x.name for x in pe.columns if x.kind == "parent")
        pk = pe.columns[0].name
        pname = pe.columns[1].name
        match r.randint(0, 6):
            case 0:
                w = p(" WHERE {w}", w=self.where(pe, "a")) if r.random() < 0.6 else P("", "")
                return p(
                    "SELECT {c} FROM {a} a, {b} b WHERE {j}{wo}",
                    "SELECT {c} FROM {a} a LEFT JOIN {b} b ON {j}{w}",
                    c=cols,
                    a=pe.name,
                    b=ev.name,
                    j=side,
                    wo=w.o.replace(" WHERE ", " AND "),
                    w=w.s,
                )
            case 1 | 2:
                return p(
                    "SELECT {c} FROM {a} a, {b} b WHERE {j} AND b.{x}(+) = '{v}'",
                    "SELECT {c} FROM {a} a LEFT JOIN {b} b ON {j} AND b.{x} = '{v}'",
                    c=cols,
                    a=pe.name,
                    b=ev.name,
                    j=side,
                    x=c.name,
                    v=v,
                )
            case 3:
                return p(
                    "SELECT {k} FROM {a} a, {b} b WHERE {j} AND {bk} IS NULL",
                    "SELECT {k} FROM {a} a LEFT JOIN {b} b ON {j} WHERE {bk} IS NULL",
                    k=k,
                    a=pe.name,
                    b=ev.name,
                    j=side,
                    bk=self.key(ev, "b"),
                )
            case 4:
                return p(
                    "SELECT {bk}, a.{n}, c.{n} AS parent_name FROM {b} b, {a} a, {a} c WHERE {fk} = {k}(+) AND a.{par} = c.{pk}(+)",
                    "SELECT {bk}, a.{n}, c.{n} AS parent_name FROM {b} b LEFT JOIN {a} a ON {fk} = {k} LEFT JOIN {a} c ON a.{par} = c.{pk}",
                    bk=self.key(ev, "b"),
                    n=pname,
                    b=ev.name,
                    a=pe.name,
                    fk=fk,
                    k=k,
                    par=parent,
                    pk=pk,
                )
            case 5:
                return p(
                    "SELECT {k}, COUNT({bk}) AS n, NVL(SUM({x}), 0) AS total FROM {a} a, {b} b WHERE {j} GROUP BY {k}",
                    "SELECT {k}, COUNT({bk}) AS n, coalesce(SUM({x}), 0) AS total FROM {a} a LEFT JOIN {b} b ON {j} GROUP BY {k}",
                    k=k,
                    bk=self.key(ev, "b"),
                    x=self.col(ev, "dec", a="b"),
                    a=pe.name,
                    b=ev.name,
                    j=side,
                )
            case _:
                return p(
                    "SELECT {bk}, {e} AS info, a.{n} FROM {b} b, {a} a WHERE {fk} = {k}{w}",
                    "SELECT {bk}, {e} AS info, a.{n} FROM {b} b JOIN {a} a ON {fk} = {k}{ws}",
                    bk=self.key(ev, "b"),
                    e=self.any(ev, "b"),
                    n=pname,
                    b=ev.name,
                    a=pe.name,
                    fk=fk,
                    k=k,
                    **(lambda w: dict(w=" AND " + w.o, ws=" WHERE " + w.s))(self.where(ev, "b")),
                )

    def top(self) -> P:
        r, t = self.r, self.table()
        k, x, n = self.key(t), self.col(t, "dec", "date"), r.randint(2, 15)
        inner = p("SELECT {k}, {x} FROM {t}{w} {o}", k=k, x=x, t=t.name, w=self._filter(t, 0.3), o=self.order(t))
        match r.randint(0, 5):
            case 0 | 1:
                return p("SELECT * FROM ({q}) WHERE ROWNUM <= {n}", "{q} LIMIT {n}", q=inner, n=n)
            case 2:
                return p(
                    "SELECT {k} FROM ({q}) WHERE ROWNUM < {m}",
                    "SELECT {k} FROM ({q} LIMIT {n})",
                    k=k,
                    q=inner,
                    n=n,
                    m=n + 1,
                )
            case 3:
                return p("{q} FETCH FIRST {n} ROWS ONLY", "{q} LIMIT {n}", q=inner, n=n)
            case 4:
                m = r.randint(1, 8)
                return p("{q} OFFSET {m} ROWS FETCH NEXT {n} ROWS ONLY", "{q} LIMIT {n} OFFSET {m}", q=inner, n=n, m=m)
            case _:
                o, s = r.choice([("DESC", "DESC NULLS FIRST"), ("", "ASC NULLS LAST")])
                return p(
                    "SELECT {k}, {x} FROM {t} ORDER BY {x} {o} FETCH FIRST {n} ROWS WITH TIES",
                    "SELECT {k}, {x} FROM (SELECT {k}, {x}, rank() OVER (ORDER BY {x} {s}) AS rk FROM {t}) WHERE rk <= {n} ORDER BY {x} {s}",
                    k=k,
                    x=x,
                    t=t.name,
                    n=n,
                    o=o,
                    s=s,
                )

    def tree(self) -> P:
        r, t = self.r, self.staff
        k, par, name = t.columns[0].name, next(c.name for c in t.columns if c.kind == "tree"), t.columns[1].name
        c, vals = self.cat(t)
        v = r.choice(vals)
        start = r.choice([f"{par} IS NULL", f"{k} = 1"])
        prior = r.choice([f"PRIOR {k} = {par}", f"{par} = PRIOR {k}"])
        rec = "WITH RECURSIVE t({cols}) AS (SELECT {base} FROM {t} WHERE {st} UNION ALL SELECT {step} FROM {t} c JOIN t ON c.{par} = t.{k}) "
        parts = dict(t=t.name, st=start, par=par, k=k, name=name, c=c.name, v=v, prior=prior)
        lvl = r.choice(["depth", "lvl", "tree_level"])
        match r.randint(0, 6):
            case 0 | 1:
                return p(
                    "SELECT {k}, {name}, LEVEL AS {lvl} FROM {t} START WITH {st} CONNECT BY {prior}",
                    rec.replace("{cols}", "{k}, {name}, {lvl}")
                    .replace("{base}", "{k}, {name}, 1")
                    .replace("{step}", "c.{k}, c.{name}, t.{lvl} + 1")
                    + "SELECT {k}, {name}, {lvl} FROM t",
                    lvl=lvl,
                    **parts,
                )
            case 2:
                sep, col = r.choice(["/", ">", "."]), r.choice([k, name])
                return p(
                    "SELECT {k}, SYS_CONNECT_BY_PATH({col}, '{sep}') AS path FROM {t} START WITH {st} CONNECT BY {prior}",
                    rec.replace("{cols}", "{k}, path")
                    .replace("{base}", "{k}, concat('{sep}', cast({col} AS STRING))")
                    .replace("{step}", "c.{k}, concat(t.path, '{sep}', cast(c.{col} AS STRING))")
                    + "SELECT {k}, path FROM t",
                    sep=sep,
                    col=col,
                    **parts,
                )
            case 3:
                return p(
                    "SELECT LEVEL AS {lvl}, COUNT(*) AS n FROM {t} START WITH {st} CONNECT BY {prior} GROUP BY LEVEL",
                    rec.replace("{cols}", "{k}, {lvl}")
                    .replace("{base}", "{k}, 1")
                    .replace("{step}", "c.{k}, t.{lvl} + 1")
                    + "SELECT {lvl}, COUNT(*) AS n FROM t GROUP BY {lvl}",
                    lvl=lvl,
                    **parts,
                )
            case 4:
                return p(
                    "SELECT {k}, LEVEL AS {lvl} FROM {t} WHERE {c} = '{v}' START WITH {st} CONNECT BY {prior}",
                    rec.replace("{cols}", "{k}, {c}, {lvl}")
                    .replace("{base}", "{k}, {c}, 1")
                    .replace("{step}", "c.{k}, c.{c}, t.{lvl} + 1")
                    + "SELECT {k}, {lvl} FROM t WHERE {c} = '{v}'",
                    lvl=lvl,
                    **parts,
                )
            case 5:
                n = r.randint(4, t.size - 1)
                return p(
                    "SELECT {k}, LEVEL AS {lvl} FROM {t} START WITH {k} = {n} CONNECT BY {up}",
                    "WITH RECURSIVE t({k}, {par}, {lvl}) AS (SELECT {k}, {par}, 1 FROM {t} WHERE {k} = {n} UNION ALL SELECT c.{k}, c.{par}, t.{lvl} + 1 "
                    "FROM {t} c JOIN t ON c.{k} = t.{par}) SELECT {k}, {lvl} FROM t",
                    n=n,
                    lvl=lvl,
                    up=r.choice([f"PRIOR {par} = {k}", f"{k} = PRIOR {par}"]),
                    **parts,
                )
            case _:
                n = r.randint(2, 3)
                return p(
                    "SELECT {k} FROM {t} START WITH {st} CONNECT BY {prior} AND LEVEL <= {n}",
                    rec.replace("{cols}", "{k}, {lvl}")
                    .replace("{base}", "{k}, 1")
                    .replace("{step}", "c.{k}, t.{lvl} + 1")
                    .replace("= t.{k})", "= t.{k} WHERE t.{lvl} < {n})")
                    + "SELECT {k} FROM t",
                    n=n,
                    lvl=lvl,
                    **parts,
                )

    def window(self) -> P:
        r, t = self.r, self.table()
        k, x, d = self.key(t), self.col(t, "dec"), self.col(t, "date")
        g = self.fk if t is self.events and r.random() < 0.6 else p(self.cat(t)[0].name)
        up = r.random() < 0.5
        od, sd = ("", " NULLS LAST") if up else (" DESC", " DESC NULLS FIRST")
        part = r.choice(["PARTITION BY {g} ", "PARTITION BY {g} ", ""])
        match r.randint(0, 8):
            case 0:
                y = r.choice([x, d])
                return p(
                    "SELECT * FROM (SELECT {k}, ROW_NUMBER() OVER (PARTITION BY {g} ORDER BY {y}"
                    + od
                    + ", {k}) AS rn FROM {t}) WHERE rn = {n}",
                    "SELECT * FROM (SELECT {k}, row_number() OVER (PARTITION BY {g} ORDER BY {y}"
                    + sd
                    + ", {k}) AS rn FROM {t}) WHERE rn = {n}",
                    k=k,
                    g=g,
                    y=y,
                    t=t.name,
                    n=r.choice([1, 1, 2]),
                )
            case 1 | 2:
                f = r.choice(["RANK", "DENSE_RANK"])
                return p(
                    "SELECT {k}, {f}() OVER (" + part + "ORDER BY {x}" + od + ") AS pos FROM {t}",
                    "SELECT {k}, {h}() OVER (" + part + "ORDER BY {x}" + sd + ") AS pos FROM {t}",
                    k=k,
                    g=g,
                    x=x,
                    t=t.name,
                    f=f,
                    h=f.lower(),
                )
            case 3:
                return p(
                    "SELECT {k}, {f}({x}) OVER (PARTITION BY {g} ORDER BY {k} ROWS {fr}) AS run FROM {t}",
                    k=k,
                    x=x,
                    g=g,
                    t=t.name,
                    f=r.choice(["SUM", "MAX", "COUNT"]),
                    fr=r.choice(
                        [
                            "UNBOUNDED PRECEDING",
                            "BETWEEN 2 PRECEDING AND CURRENT ROW",
                            "BETWEEN 1 PRECEDING AND 1 FOLLOWING",
                        ]
                    ),
                )
            case 4:
                f = r.choice(["LAG", "LEAD"])
                return p(
                    "SELECT {k}, {f}({x}) OVER (PARTITION BY {g} ORDER BY {k}) AS other FROM {t}",
                    k=k,
                    x=self.r.choice([x, d]),
                    g=g,
                    t=t.name,
                    f=f,
                )
            case 5:
                return p(
                    "SELECT {k}, ROUND({d} - LAG({d}) OVER (PARTITION BY {g} ORDER BY {k}), 3) AS gap FROM {t}",
                    "SELECT {k}, round(timestampdiff(SECOND, LAG({d}) OVER (PARTITION BY {g} ORDER BY {k}), {d}) / 86400, 3) AS gap FROM {t}",
                    k=k,
                    d=d,
                    g=g,
                    t=t.name,
                )
            case 6:
                return p(
                    "SELECT {k}, LAST_VALUE({x} IGNORE NULLS) OVER (PARTITION BY {g} ORDER BY {k} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS known FROM {t}",
                    "SELECT {k}, last_value({x}) IGNORE NULLS OVER (PARTITION BY {g} ORDER BY {k} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS known FROM {t}",
                    k=k,
                    x=x,
                    g=g,
                    t=t.name,
                )
            case 7:
                return p(
                    "SELECT {k}, ROUND(RATIO_TO_REPORT({x}) OVER ({b}), 4) AS part FROM {t} WHERE {x} > 0",
                    "SELECT {k}, round({x} / SUM({x}) OVER ({b}), 4) AS part FROM {t} WHERE {x} > 0",
                    k=k,
                    x=x,
                    t=t.name,
                    b=p(part.strip(), g=g),
                )
            case _:
                return p(
                    "SELECT {k}, {x} - ROUND(AVG({x}) OVER (PARTITION BY {g}), 2) AS diff, COUNT(*) OVER () AS n FROM {t}{w}",
                    "SELECT {k}, {x} - round(avg({x}) OVER (PARTITION BY {g}), 2) AS diff, COUNT(*) OVER () AS n FROM {t}{w}",
                    k=k,
                    x=x,
                    g=g,
                    t=t.name,
                    w=self._filter(t),
                )

    def reshape(self) -> P:
        """KEEP, PIVOT and ROLLUP."""
        r, t = self.r, self.table()
        x, _k = self.col(t, "dec"), self.key(t)
        c, vals = self.cat(t)
        other = [y for y in t.columns if y.kind.startswith("fk:")] or [t.columns[4 if t is self.people else 2]]
        g = p(other[0].name)
        match r.randint(0, 4):
            case 0 | 1:
                f, end = r.choice(["MAX", "MIN", "SUM"]), r.choice(["FIRST", "LAST"])
                d = self.col(t, "date")
                nulls = "NULLS LAST" if end == "FIRST" else "DESC NULLS FIRST"
                return p(
                    "SELECT {c}, {f}({x}) KEEP (DENSE_RANK {end} ORDER BY {d}) AS val FROM {t} GROUP BY {c}",
                    "SELECT {c}, {f}(CASE WHEN rk = 1 THEN {x} END) AS val FROM (SELECT *, dense_rank() OVER (PARTITION BY {c} ORDER BY {d} {nulls}) AS rk FROM {t}) GROUP BY {c}",
                    c=r.choice([p(c.name), g]),
                    f=f,
                    x=x,
                    d=d,
                    end=end,
                    nulls=nulls,
                    t=t.name,
                )
            case 2:
                names = r.sample(vals, min(len(vals), r.randint(2, 3)))
                o = ", ".join(f"'{v}' AS {v.lower()}_n" for v in names)
                s = ", ".join(f"count_if({c.name} = '{v}') AS {v.lower()}_n" for v in names)
                return p(
                    "SELECT * FROM (SELECT {g}, {c} FROM {t}) PIVOT (COUNT(*) FOR {c} IN ({o}))",
                    "SELECT {g}, {s} FROM {t} GROUP BY {g}",
                    g=g,
                    c=c.name,
                    t=t.name,
                    o=o,
                    s=s,
                )
            case 3:
                names = r.sample(vals, 2)
                o = ", ".join(f"'{v}' AS {v.lower()}_sum" for v in names)
                s = ", ".join(f"SUM(CASE WHEN {c.name} = '{v}' THEN {x.s} END) AS {v.lower()}_sum" for v in names)
                return p(
                    "SELECT * FROM (SELECT {g}, {c}, {x} FROM {t}) PIVOT (SUM({x}) FOR {c} IN ({o}))",
                    "SELECT {g}, {s} FROM {t} GROUP BY {g}",
                    g=g,
                    c=c.name,
                    x=x,
                    t=t.name,
                    o=o,
                    s=s,
                )
            case _:
                return p(
                    "SELECT {c}, {l} COUNT(*) AS n, SUM({x}) AS total FROM {t} GROUP BY ROLLUP({c})",
                    "SELECT {c}, {m} COUNT(*) AS n, SUM({x}) AS total FROM {t} GROUP BY ROLLUP({c})",
                    c=c.name,
                    x=x,
                    t=t.name,
                    **r.choice(
                        [
                            dict(l=f"GROUPING({c.name}) AS g,", m=f"grouping({c.name}) AS g,"),
                            dict(
                                l=f"DECODE(GROUPING({c.name}), 1, 'all', {c.name}) AS lab,",
                                m=f"CASE WHEN grouping({c.name}) = 1 THEN 'all' ELSE {c.name} END AS lab,",
                            ),
                        ]
                    ),
                )

    def rows_from_nothing(self) -> P:
        r, ev = self.r, self.events
        n, d = r.randint(3, 40), self.col(ev, "date")
        y, m = r.choice([2023, 2024]), r.randint(1, 12)
        start = P(f"DATE '{y}-{m:02d}-01'", f"TIMESTAMP_NTZ '{y}-{m:02d}-01 00:00:00'")
        match r.randint(0, 5):
            case 0:
                return p(
                    "SELECT LEVEL AS n FROM dual CONNECT BY LEVEL <= {n}", "SELECT explode(sequence(1, {n})) AS n", n=n
                )
            case 1:
                return p(
                    "SELECT {s} + LEVEL - 1 AS d FROM dual CONNECT BY LEVEL <= {n}",
                    "SELECT explode(sequence({s}, {s} + INTERVAL {m} DAY, INTERVAL 1 DAY)) AS d",
                    s=start,
                    n=n,
                    m=n - 1,
                )
            case 2:
                n = r.randint(2, 14)
                return p(
                    "SELECT ADD_MONTHS({s}, LEVEL - 1) AS m FROM dual CONNECT BY LEVEL <= {n}",
                    "SELECT explode(sequence({s}, {s} + INTERVAL {m} MONTH, INTERVAL 1 MONTH)) AS m",
                    s=start,
                    n=n,
                    m=n - 1,
                )
            case 3 | 4:
                return p(
                    "SELECT c.d, COUNT(e.{k}) AS n FROM (SELECT {s} + LEVEL - 1 AS d FROM dual CONNECT BY LEVEL <= {n}) c LEFT JOIN {t} e ON TRUNC(e.{x}) = c.d GROUP BY c.d ORDER BY c.d",
                    "SELECT c.d, COUNT(e.{k}) AS n FROM (SELECT explode(sequence({s}, {s} + INTERVAL {m} DAY, INTERVAL 1 DAY)) AS d) c LEFT JOIN {t} e ON date_trunc('DAY', e.{x}) = c.d GROUP BY c.d ORDER BY c.d",
                    k=self.key(ev),
                    s=start,
                    n=n,
                    m=n - 1,
                    t=ev.name,
                    x=d,
                )
            case _:
                return p(
                    "SELECT {a} AS a, {b} AS b FROM dual",
                    "SELECT {a} AS a, {b} AS b",
                    a=r.choice(
                        [
                            p("'x' || NULL", "concat('x', '')"),
                            p("NVL(NULL, 5)", "coalesce(NULL, 5)"),
                            p("7 / 2"),
                            p("GREATEST(3, NULL)", "cast(NULL AS INT)"),
                        ]
                    ),
                    b=r.choice(
                        [
                            p("LAST_DAY({s})", "last_day({s})", s=start),
                            p("ADD_MONTHS({s}, 1)", "add_months({s}, 1)", s=start),
                            start,
                        ]
                    ),
                )

    def nested(self) -> P:
        """Subqueries, set operations and simple WITH blocks."""
        r, pe, ev = self.r, self.people, self.events
        k, fk, x, d = self.key(pe), self.fk, self.col(ev, "dec"), self.col(ev, "date")
        t = self.table()
        c, _ = self.cat(t)
        base = dict(k=k, fk=fk, x=x, d=d, a=pe.name, b=ev.name, bk=self.key(ev), t=t.name, tk=self.key(t), c=c.name)
        match r.randint(0, 8):
            case 0:
                return p(
                    "SELECT p.{k}, (SELECT {f}({x}) FROM {b} e WHERE e.{fk} = p.{k}) AS v FROM {a} p",
                    f=r.choice(["COUNT", "MAX", "SUM"]),
                    **base,
                )
            case 1:
                return p(
                    "SELECT e.{fk}, e.{bk} FROM {b} e WHERE e.{d} = (SELECT MAX(y.{d}) FROM {b} y WHERE y.{fk} = e.{fk})",
                    **base,
                )
            case 2:
                return p(
                    "SELECT {k} FROM {a} WHERE {k} NOT IN (SELECT {fk} FROM {b} WHERE {w})", w=self.where(ev), **base
                )
            case 3:
                return p(
                    "SELECT p.{k} FROM {a} p WHERE {n}EXISTS (SELECT 1 FROM {b} e WHERE e.{fk} = p.{k} AND {w})",
                    n=r.choice(["", "NOT "]),
                    w=self.where(ev, "e"),
                    **base,
                )
            case 4 | 5:
                o = self.col(t, "text")
                return p(
                    "SELECT {c}, {o} FROM {t} MINUS SELECT {c}, {o} FROM {t} WHERE {w}",
                    "SELECT {c}, {o} FROM {t} EXCEPT SELECT {c}, {o} FROM {t} WHERE {w}",
                    o=o,
                    w=self.where(t),
                    **base,
                )
            case 6:
                return p(
                    "SELECT {c} AS k, COUNT(*) AS n FROM {t} GROUP BY {c} UNION ALL SELECT 'all', {n} FROM dual",
                    "SELECT {c} AS k, COUNT(*) AS n FROM {t} GROUP BY {c} UNION ALL SELECT 'all', {n}",
                    n=r.randint(1, 99),
                    **base,
                )
            case 7:
                inner = p(
                    "SELECT {fk}, COUNT(*) AS n, MAX({d}) AS last_d FROM {b}{w} GROUP BY {fk}",
                    w=self._filter(ev),
                    **base,
                )
                return p(
                    "WITH s AS ({q}) SELECT p.{k}, NVL(s.n, 0) AS n, TO_CHAR(s.last_d, 'YYYY-MM-DD') AS last_d FROM {a} p, s WHERE p.{k} = s.{fk}(+)",
                    "WITH s AS ({q}) SELECT p.{k}, coalesce(s.n, 0) AS n, date_format(s.last_d, 'yyyy-MM-dd') AS last_d FROM {a} p LEFT JOIN s ON p.{k} = s.{fk}",
                    q=inner,
                    **base,
                )
            case _:
                inner = p("SELECT {tk}, {e} AS v FROM {t}", e=self.number(t), **base)
                return p(
                    "WITH s AS ({q}) SELECT COUNT(*) AS n, MAX(v) AS hi FROM s WHERE v > {n}",
                    q=inner,
                    n=r.randint(0, 50),
                )


SHAPES: dict[str, tuple[Callable[[Writer], P], int]] = {
    "project": (Writer.project, 36),
    "group": (Writer.group, 16),
    "outer": (Writer.outer, 8),
    "top": (Writer.top, 8),
    "tree": (Writer.tree, 6),
    "window": (Writer.window, 10),
    "reshape": (Writer.reshape, 6),
    "rows": (Writer.rows_from_nothing, 4),
    "nested": (Writer.nested, 8),
}


def restyle(sql: str, rng: random.Random) -> str:
    """Oracle code in the wild is not neat: sometimes lower case, sometimes one clause a line. Quoted text is left alone."""
    parts = re.split(r"('[^']*')", sql)
    if rng.random() < 0.35:
        parts = [x if x.startswith("'") else x.lower() for x in parts]
    if rng.random() < 0.35:
        parts = [
            x
            if x.startswith("'")
            else re.sub(
                r" (FROM|WHERE|GROUP BY|ORDER BY|HAVING|START WITH|CONNECT BY|UNION ALL|MINUS)\b",
                r"\n\1",
                x,
                flags=re.I,
            )
            for x in parts
        ]
    return "".join(parts)


def write(dbs: tuple[Database, ...], n: int, seed: int) -> Iterator[dict[str, str]]:
    """`n` different unchecked pairs, spread evenly over the databases."""
    rng, seen = random.Random(seed), set()
    names, weights = list(SHAPES), [w for _, w in SHAPES.values()]
    while len(seen) < n:
        db, shape = rng.choice(dbs), rng.choices(names, weights)[0]
        pair = SHAPES[shape][0](Writer(db, rng))
        if pair.o.lower() in seen:
            continue
        seen.add(pair.o.lower())
        yield {"db": db.name, "shape": shape, "oracle": restyle(pair.o, rng), "spark": pair.s}


def check(
    pairs: list[dict[str, str]], dbs: dict[str, Database], oracle: Oracle, spark: Spark, threads: int = 10
) -> list[tuple[dict[str, str], str]]:
    """Run every pair in both engines on both seeds. Returns each pair with '' or the reason it was thrown out."""
    for db in {x["db"] for x in pairs}:
        for seed in (1, 2):
            oracle.load(dbs[db], seed)
            spark.load(dbs[db], seed)

    def one(x: dict[str, str]) -> str:
        found = 0
        try:
            for seed in (1, 2):
                want, got = oracle.query(x["oracle"], dbs[x["db"]], seed), spark.query(x["spark"], dbs[x["db"]], seed)
                if not same(want, got, is_ordered(x["oracle"])):
                    return "different answers"
                found += len(want)
        except QueryError as ex:
            return str(ex)
        return "" if found else "no rows on either seed"

    with ThreadPoolExecutor(threads) as pool:
        return list(zip(pairs, pool.map(one, pairs), strict=True))
