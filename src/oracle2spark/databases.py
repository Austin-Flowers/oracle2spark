"""The databases the queries run on: one for the benchmark, five others for the training pairs.

Each database is a handful of small tables full of the values that make dialects disagree: nulls, dates with a time
part, month ends, ties, halves that round. The same rows go into Oracle and Spark, so a different answer can only come
from the query. `rows()` is seeded: a query has to agree on two different seeds before it counts as right.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal


@dataclass(frozen=True)
class Column:
    name: str
    type: str  # id, int, dec, text, date
    kind: str = ""  # what to fill it with
    nullable: float = 0.0  # share of nulls

    @property
    def oracle(self) -> str:
        return {"id": "NUMBER(10)", "int": "NUMBER(10)", "dec": "NUMBER(12,2)", "text": "VARCHAR2(60)", "date": "DATE"}[
            self.type
        ]

    @property
    def spark(self) -> str:
        # An Oracle DATE has a time of day, so its Spark counterpart is a timestamp without time zone, never DATE.
        return {"id": "INT", "int": "INT", "dec": "DECIMAL(12,2)", "text": "STRING", "date": "TIMESTAMP_NTZ"}[self.type]


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    size: int


@dataclass(frozen=True)
class Database:
    name: str
    tables: tuple[Table, ...]

    def table(self, name: str) -> Table:
        return next(t for t in self.tables if t.name == name)

    def describe(self) -> str:
        """The schema as the translator sees it: Spark types, one table a line."""
        return "\n".join(f"{t.name}({', '.join(f'{c.name} {c.spark}' for c in t.columns)})" for t in self.tables)


def _c(spec: str) -> Column:
    """'name type kind null%' in short form, e.g. 'closed_at date date 30'."""
    name, type_, *rest = spec.split()
    kind = rest[0] if rest else ""
    return Column(name, type_, kind, float(rest[1]) / 100 if len(rest) > 1 else 0.0)


def _t(name: str, size: int, *cols: str) -> Table:
    return Table(name, tuple(_c(c) for c in cols), size)


BENCH = Database(
    "utility",
    (
        _t(
            "customers",
            24,
            "customer_id id key",
            "full_name text person",
            "nickname text word 45",
            "segment text cat:RES,COM,IND 8",
            "city text city 10",
            "signup_date date date",
            "credit_limit dec money 25",
            "referred_by int parent",
        ),
        _t(
            "meters",
            40,
            "meter_id id key",
            "customer_id int fk:customers",
            "serial_no text code",
            "meter_type text cat:ELEC,GAS,WATER",
            "installed_on date date",
            "removed_on date date 60",
            "multiplier dec ratio 15",
        ),
        _t(
            "readings",
            160,
            "reading_id id key",
            "meter_id int fk:meters",
            "read_at date datetime",
            "usage_kwh dec money 10",
            "reader_note text note 55",
            "estimated text cat:Y,N",
        ),
        _t(
            "technicians",
            16,
            "tech_id id key",
            "tech_name text person",
            "manager_id int tree",
            "region text cat:NORTH,SOUTH,EAST,WEST 12",
            "hired_on date date",
            "hourly_rate dec money",
            "bonus_pct dec ratio 35",
        ),
        _t(
            "work_orders",
            70,
            "order_id id key",
            "meter_id int fk:meters",
            "tech_id int fk:technicians 15",
            "status text cat:OPEN,DONE,HOLD,CANCELLED",
            "opened_at date datetime",
            "closed_at date datetime 35",
            "parts_cost dec money 20",
            "labor_cost dec money 20",
            "summary text note 20",
        ),
    ),
)

TRAINING = (
    Database(
        "shop",
        (
            _t(
                "buyers",
                22,
                "buyer_id id key",
                "buyer_name text person",
                "alias text word 40",
                "tier text cat:GOLD,SILVER,BASIC 10",
                "town text city 12",
                "joined_on date date",
                "spend_cap dec money 25",
                "invited_by int parent",
            ),
            _t(
                "orders",
                90,
                "order_no id key",
                "buyer_id int fk:buyers 6",
                "state text cat:NEW,PAID,SENT,RETURNED",
                "placed_at date datetime",
                "shipped_at date datetime 35",
                "goods_total dec money 12",
                "freight dec money 25",
                "remark text note 45",
            ),
            _t(
                "clerks",
                14,
                "clerk_id id key",
                "clerk_name text person",
                "boss_id int tree",
                "branch text cat:MAIN,AIRPORT,HARBOR 10",
                "started_on date date",
                "wage dec money",
                "commission dec ratio 35",
            ),
        ),
    ),
    Database(
        "clinic",
        (
            _t(
                "patients",
                24,
                "patient_id id key",
                "patient_name text person",
                "preferred_name text word 45",
                "plan_code text cat:HMO,PPO,SELF 10",
                "home_city text city 10",
                "birth_date date date",
                "copay dec money 30",
                "guarantor_id int parent",
            ),
            _t(
                "visits",
                100,
                "visit_id id key",
                "patient_id int fk:patients 5",
                "outcome text cat:SEEN,NOSHOW,MOVED",
                "checkin_at date datetime",
                "checkout_at date datetime 30",
                "charge dec money 10",
                "adjustment dec money 30",
                "triage_note text note 45",
            ),
            _t(
                "staff",
                15,
                "staff_id id key",
                "staff_name text person",
                "supervisor_id int tree",
                "ward text cat:ER,ICU,PEDS 12",
                "hired_at date date",
                "salary dec money",
                "shift_pct dec ratio 30",
            ),
        ),
    ),
    Database(
        "library",
        (
            _t(
                "members",
                22,
                "member_id id key",
                "member_name text person",
                "pen_name text word 50",
                "grade text cat:ADULT,TEEN,CHILD 9",
                "suburb text city 12",
                "enrolled_on date date",
                "fine_limit dec money 25",
                "sponsor_id int parent",
            ),
            _t(
                "loans",
                95,
                "loan_id id key",
                "member_id int fk:members 6",
                "loan_state text cat:OUT,BACK,LOST",
                "borrowed_at date datetime",
                "returned_at date datetime 35",
                "fine dec money 20",
                "waived dec money 35",
                "desk_note text note 50",
            ),
            _t(
                "librarians",
                14,
                "lib_id id key",
                "lib_name text person",
                "reports_to int tree",
                "floor_name text cat:GROUND,FIRST,ATTIC 10",
                "since_date date date",
                "stipend dec money",
                "uplift dec ratio 30",
            ),
        ),
    ),
    Database(
        "transit",
        (
            _t(
                "drivers",
                20,
                "driver_id id key",
                "driver_name text person",
                "callsign text word 45",
                "licence text cat:A,B,C 10",
                "depot_city text city 10",
                "certified_on date date",
                "allowance dec money 25",
                "mentor_id int parent",
            ),
            _t(
                "trips",
                110,
                "trip_id id key",
                "driver_id int fk:drivers 7",
                "trip_status text cat:PLANNED,RUN,SKIPPED",
                "departed_at date datetime",
                "arrived_at date datetime 30",
                "fare_total dec money 12",
                "toll dec money 30",
                "incident text note 50",
            ),
            _t(
                "inspectors",
                13,
                "inspector_id id key",
                "inspector_name text person",
                "chief_id int tree",
                "zone text cat:INNER,OUTER,RURAL 12",
                "appointed_on date date",
                "pay dec money",
                "premium dec ratio 35",
            ),
        ),
    ),
    Database(
        "payroll",
        (
            _t(
                "employees",
                24,
                "emp_id id key",
                "emp_name text person",
                "known_as text word 45",
                "contract text cat:FT,PT,TEMP 10",
                "office text city 10",
                "hire_date date date",
                "advance dec money 30",
                "buddy_id int parent",
            ),
            _t(
                "payslips",
                100,
                "slip_id id key",
                "emp_id int fk:employees 6",
                "slip_status text cat:DRAFT,SENT,VOID",
                "issued_at date datetime",
                "paid_at date datetime 35",
                "gross dec money 8",
                "deduction dec money 25",
                "memo text note 45",
            ),
            _t(
                "managers",
                15,
                "mgr_id id key",
                "mgr_name text person",
                "parent_mgr int tree",
                "division text cat:OPS,FIN,TECH 10",
                "promoted_on date date",
                "base_pay dec money",
                "bonus_rate dec ratio 30",
            ),
        ),
    ),
)

ALL = {d.name: d for d in (BENCH, *TRAINING)}

_FIRST = [
    "Ana",
    "Ben",
    "Chloe",
    "Dev",
    "Elena",
    "Farid",
    "Grace",
    "Hugo",
    "Ines",
    "Jamal",
    "Kira",
    "Luis",
    "Mona",
    "Nils",
    "Omar",
    "Priya",
    "Quinn",
    "Rosa",
    "Sam",
    "Tara",
]
_LAST = ["O'Brien", "Smith-Jones", "de la Cruz", "Nguyen", "Lopez", "van Dyk", "Okafor", "McCall", "Ito", "Weiss"]
_CITY = ["Austin", "Bella Vista", "Cedar Falls", "Dover", "El Paso", "Fort-Wayne", "Gary"]
_WORDS = ["Ace", "bolt", "Cy", "dot", "Echo", "flux", "Gus"]
_NOTES = [
    "gate locked",
    "Dog on site",
    "call 555-0142 first",
    "ref A17, B22",
    "meter 09 replaced",
    "no access; retry",
    "  padded  ",
    "100% ok",
    "under_score",
    "gate locked, dog on site",
]
_EDGE_DAYS = [
    datetime(2024, 1, 31),
    datetime(2024, 2, 29),
    datetime(2023, 2, 28),
    datetime(2024, 12, 31),
    datetime(2024, 4, 30),
    datetime(2025, 1, 1),
]


def _value(col: Column, i: int, size: int, rng: random.Random, sizes: dict[str, int]):
    if rng.random() < col.nullable:
        return None
    kind, _, arg = col.kind.partition(":")
    match kind:
        case "key":
            return i
        case "fk":
            return rng.randint(1, sizes[arg])
        case "parent":  # refers to an earlier row; about half have none
            return rng.randint(1, i - 1) if i > 2 and rng.random() < 0.55 else None
        case "tree":  # one or two roots, every other row under an earlier one
            return None if i == 1 or i == size else rng.randint(max(1, i - 6), i - 1)
        case "person":
            return f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
        case "city":
            return rng.choice(_CITY)
        case "word":
            return rng.choice(_WORDS)
        case "code":
            return f"{rng.choice('ABC')}{rng.randint(1, 99):03d}-{rng.randint(1, 20)}"
        case "note":
            return rng.choice(_NOTES)
        case "cat":
            return rng.choice(arg.split(","))
        case "money":  # plenty of ties and halves
            return Decimal(rng.choice([rng.randint(0, 40) * 25, rng.randint(1, 99999), 1250, 12550, -1550])) / 100
        case "ratio":
            return Decimal(rng.choice([0, 50, 100, 125, 150, 250])) / 100
        case "date":
            return (
                rng.choice(_EDGE_DAYS)
                if rng.random() < 0.3
                else datetime(2023, 1, 1) + timedelta(days=rng.randint(0, 900))
            )
        case "datetime":
            day = (
                rng.choice(_EDGE_DAYS)
                if rng.random() < 0.2
                else datetime(2024, 1, 1) + timedelta(days=rng.randint(0, 420))
            )
            return day + timedelta(seconds=rng.choice([0, 43200, rng.randint(0, 86399)]))
    raise ValueError(f"unknown kind {col.kind!r}")


def rows(db: Database, seed: int) -> dict[str, list[tuple]]:
    sizes = {t.name: t.size for t in db.tables}
    out = {}
    for t in db.tables:
        rng = random.Random(f"{db.name}/{t.name}/{seed}")
        out[t.name] = [tuple(_value(c, i, t.size, rng, sizes) for c in t.columns) for i in range(1, t.size + 1)]
    return out
