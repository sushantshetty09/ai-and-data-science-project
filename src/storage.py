"""Save assessments to Neon Postgres when DATABASE_URL is set."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS assessments (
    id             BIGSERIAL PRIMARY KEY,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    inputs         JSONB NOT NULL,
    details        JSONB,
    decision       TEXT NOT NULL,
    approval_score DOUBLE PRECISION NOT NULL,
    naive_bayes    DOUBLE PRECISION NOT NULL,
    decision_tree  DOUBLE PRECISION NOT NULL
)
"""
INSERT = """
INSERT INTO assessments (inputs, details, decision, approval_score, naive_bayes, decision_tree)
VALUES (%s, %s, %s, %s, %s, %s)
RETURNING id
"""
CONNECT_TIMEOUT_SECONDS = 10
POOL_MAX_SIZE = 4
POOL_MAX_IDLE_SECONDS = 240


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE lines into os.environ without overriding real variables."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class Store:
    def __init__(self, url: str) -> None:
        self.url = url
        self.pool = ConnectionPool(
            url, min_size=1, max_size=POOL_MAX_SIZE, max_idle=POOL_MAX_IDLE_SECONDS,
            kwargs={"connect_timeout": CONNECT_TIMEOUT_SECONDS},
            check=ConnectionPool.check_connection, open=False,
        )

    @classmethod
    def from_env(cls) -> Store | None:
        url = os.environ.get("DATABASE_URL")
        return cls(url) if url else None

    def connect(self):
        """Borrow a pooled connection; it commits on success and returns to the pool."""
        return self.pool.connection()

    def init(self) -> None:
        self.pool.open(wait=True, timeout=CONNECT_TIMEOUT_SECONDS)
        with self.connect() as conn:
            conn.execute(SCHEMA)

    def close(self) -> None:
        self.pool.close()

    def save(self, inputs: dict, details: dict | None, result: dict) -> int:
        with self.connect() as conn:
            row = conn.execute(INSERT, (
                Jsonb(inputs),
                Jsonb(details) if details else None,
                result["decision"],
                result["approval_score"],
                result["models"]["naive_bayes"],
                result["models"]["decision_tree"],
            )).fetchone()
        return row[0]
