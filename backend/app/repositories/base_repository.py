"""
Base repository.

Repositories are the only layer allowed to talk to the database
connection. Services depend on repositories (ideally injected, so they
can be swapped for fakes/mocks in tests); routes and controllers never
touch a repository directly.
"""

from app.database.db import get_db


class BaseRepository:
    """Common query helpers shared by concrete repositories."""

    table_name: str = ""

    def _db(self):
        return get_db()

    def execute(self, query: str, params: tuple = ()):
        conn = self._db()
        cursor = conn.execute(query, params)
        conn.commit()
        return cursor

    def fetch_one(self, query: str, params: tuple = ()):
        cursor = self._db().execute(query, params)
        row = cursor.fetchone()
        return dict(row) if row else None

    def fetch_all(self, query: str, params: tuple = ()):
        cursor = self._db().execute(query, params)
        return [dict(row) for row in cursor.fetchall()]
