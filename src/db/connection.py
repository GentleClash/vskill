"""
SQLite connection manager for vskill database.

Provides a singleton connection with optimized pragmas and
helper methods for common query patterns.
"""

import sqlite3
import logging
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "vskill.db"

logger = logging.getLogger(__name__)


class Database:
    """Manages a SQLite connection to the vskill database."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        self._conn: Optional[sqlite3.Connection] = None
        logger.debug("Database object instantiated with path: %s", self.db_path)

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            logger.info("Opening connection to SQLite database: %s", self.db_path)
            if not self.db_path.exists():
                logger.error("Database file not found at path: %s", self.db_path)
                raise FileNotFoundError(
                    f"Database not found: {self.db_path}\n"
                    f"Run 'python data/pipeline/ingest.py' first."
                )
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA cache_size=-32000")  # 32MB cache
            self._conn.execute("PRAGMA query_only=ON")  # Read-only at runtime
            logger.debug("Database optimized pragmas applied.")
        return self._conn

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        query_flat = " ".join(sql.split())
        logger.debug("DB Execute: %s | Params: %s", query_flat, params)
        return self.conn.execute(sql, params)

    def fetchone(self, sql: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        query_flat = " ".join(sql.split())
        logger.debug("DB FetchOne: %s | Params: %s", query_flat, params)
        return self.conn.execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        query_flat = " ".join(sql.split())
        logger.debug("DB FetchAll: %s | Params: %s", query_flat, params)
        return self.conn.execute(sql, params).fetchall()

    def close(self):
        if self._conn:
            logger.info("Closing SQLite database connection: %s", self.db_path)
            self._conn.close()
            self._conn = None



# Module-level singleton
_db: Optional[Database] = None


def get_db() -> Database:
    """Get or create the module-level database singleton."""
    global _db
    if _db is None:
        _db = Database()
    return _db
