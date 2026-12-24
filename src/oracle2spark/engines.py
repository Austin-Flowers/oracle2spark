"""Run a query in Oracle or in Spark and hand back plain rows. Both hold the same data; see databases.py."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
from typing import Any

from .databases import Database, rows

ORACLE_DSN = os.environ.get("O2S_ORACLE_DSN", "localhost:15221/FREEPDB1")
ORACLE_USER = os.environ.get("O2S_ORACLE_USER", "system")
ORACLE_PASSWORD = os.environ.get("O2S_ORACLE_PASSWORD", "bench")
MAX_ROWS = 5000


class QueryError(Exception):
    """The engine refused the query. The message is its first line."""


class Oracle:
    def __init__(self) -> None:
        import oracledb

        oracledb.defaults.fetch_decimals = True
        self._db = oracledb
        self._pool = oracledb.create_pool(
            user=ORACLE_USER, password=ORACLE_PASSWORD, dsn=ORACLE_DSN, min=1, max=12, increment=1
        )

    @contextlib.contextmanager
    def _cursor(self):
        with self._pool.acquire() as con, con.cursor() as cur:
            con.call_timeout = 20_000
            yield con, cur

    def load(self, db: Database, seed: int) -> None:
        """Every database and seed gets a schema of its own, so queries use the plain table names."""
        schema = f"{db.name}_{seed}"
        with self._cursor() as (con, cur):
            cur.execute(f"DROP USER IF EXISTS {schema} CASCADE")
            cur.execute(f"CREATE USER {schema} NO AUTHENTICATION QUOTA UNLIMITED ON users")
            for t in db.tables:
                cur.execute(f"CREATE TABLE {schema}.{t.name} ({', '.join(f'{c.name} {c.oracle}' for c in t.columns)})")
                marks = ", ".join(f":{i + 1}" for i in range(len(t.columns)))
                cur.executemany(f"INSERT INTO {schema}.{t.name} VALUES ({marks})", rows(db, seed)[t.name])
            con.commit()

    def query(self, sql: str, db: Database, seed: int) -> list[tuple]:
        with self._cursor() as (_, cur):
            try:
                cur.execute(f"ALTER SESSION SET CURRENT_SCHEMA = {db.name}_{seed}")
                cur.execute(sql.strip().rstrip(";"))
                return [tuple(r) for r in cur.fetchmany(MAX_ROWS)]
            except self._db.Error as ex:
                raise QueryError(str(ex).splitlines()[0]) from None


class Spark:
    def __init__(self, threads: int = 8) -> None:
        from pyspark.sql import SparkSession

        os.environ["PYSPARK_PYTHON"] = sys.executable  # the workers must run the same Python as this process
        os.environ["TZ"] = "UTC"  # pyspark turns timestamps into local time on the way out
        time.tzset()
        self.session = (
            SparkSession.builder.master(f"local[{threads}]")
            .appName("oracle2spark")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.memory", "6g")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.sql.timestampType", "TIMESTAMP_NTZ")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.catalogImplementation", "in-memory")
            .config("spark.sql.codegen.wholeStage", "false")  # tables of 20 rows: interpreting is faster than compiling
            .getOrCreate()
        )
        self.session.sparkContext.setLogLevel("OFF")
        for noisy in ("SQLQueryContextLogger", "DataFrameQueryContextLogger"):  # refused queries are results here
            logging.getLogger(noisy).setLevel(logging.CRITICAL + 1)
        self._sessions: dict[tuple[str, int], Any] = {}

    def load(self, db: Database, seed: int) -> None:
        s = self.session.newSession()  # its own temporary views, so every database can use its plain table names
        for t in db.tables:
            ddl = ", ".join(f"{c.name} {c.spark}" for c in t.columns)
            df = s.createDataFrame(rows(db, seed)[t.name], ddl).coalesce(1).cache()
            df.count()
            df.createOrReplaceTempView(t.name)
        self._sessions[db.name, seed] = s

    def query(self, sql: str, db: Database, seed: int) -> list[tuple]:
        if (db.name, seed) not in self._sessions:
            self.load(db, seed)
        try:
            return [tuple(r) for r in self._sessions[db.name, seed].sql(sql.strip().rstrip(";")).take(MAX_ROWS)]
        except Exception as ex:
            raise QueryError((str(ex).strip() or type(ex).__name__).splitlines()[0][:300]) from None
