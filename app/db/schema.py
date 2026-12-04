from collections.abc import Callable, Iterable
from dataclasses import dataclass
import math
import os
import threading
import time
from typing import Any

from app.db.connection import DatabaseConnection

DEFAULT_ALLOWED_SQL_SCHEMAS = frozenset({"public"})
DEFAULT_ALLOWED_SQL_TABLES = frozenset({"customers", "orders"})
DISALLOWED_SQL_SCHEMAS = frozenset(
    {
        "pg_catalog",
        "information_schema",
        "pg_toast",
        "pg_temp",
        "app_internal",
    }
)
DEFAULT_SCHEMA_CACHE_TTL_SECONDS = 60.0


@dataclass
class _CachedSchemaEntry:
    schema: dict[str, Any]
    formatted_schemas: dict[int, str]
    expires_at: float


def _parse_cache_ttl(cache_ttl_seconds: float | None) -> float:
    if cache_ttl_seconds is None:
        raw = os.getenv("SCHEMA_CACHE_TTL_SECONDS")
        if raw is None or not raw.strip():
            return DEFAULT_SCHEMA_CACHE_TTL_SECONDS
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid SCHEMA_CACHE_TTL_SECONDS: {raw!r}."
            ) from exc
    else:
        if isinstance(cache_ttl_seconds, bool):
            raise ValueError("cache_ttl_seconds must be a number >= 0.")
        value = float(cache_ttl_seconds)

    if not math.isfinite(value) or value < 0:
        raise ValueError("cache_ttl_seconds must be a finite number >= 0.")
    return value


class DatabaseSchemaInspector:
    """Inspect and cache allowlist-filtered database schema metadata."""

    _TABLES_QUERY = """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = %s
        ORDER BY table_name;
    """

    _COLUMNS_QUERY = """
        SELECT
            table_name,
            column_name,
            data_type,
            is_nullable,
            column_default,
            ordinal_position
        FROM information_schema.columns
        WHERE table_schema = %s
        ORDER BY table_name, ordinal_position;
    """

    _PRIMARY_KEYS_QUERY = """
        SELECT
            tc.table_name,
            kcu.column_name
        FROM information_schema.table_constraints AS tc
        JOIN information_schema.key_column_usage AS kcu
            ON tc.constraint_name = kcu.constraint_name
            AND tc.table_schema = kcu.table_schema
            AND tc.table_name = kcu.table_name
        WHERE tc.constraint_type = 'PRIMARY KEY'
          AND tc.table_schema = %s
        ORDER BY tc.table_name, kcu.ordinal_position;
    """

    _FOREIGN_KEYS_QUERY = """
        SELECT
            tc.table_name,
            kcu.column_name,
            ccu.table_name AS referenced_table,
            ccu.column_name AS referenced_column
        FROM information_schema.table_constraints AS tc
        JOIN information_schema.key_column_usage AS kcu
            ON tc.constraint_name = kcu.constraint_name
            AND tc.table_schema = kcu.table_schema
            AND tc.table_name = kcu.table_name
        JOIN information_schema.constraint_column_usage AS ccu
            ON tc.constraint_name = ccu.constraint_name
            AND tc.table_schema = ccu.table_schema
        WHERE tc.constraint_type = 'FOREIGN KEY'
          AND tc.table_schema = %s
        ORDER BY tc.table_name, kcu.ordinal_position;
    """

    def __init__(
        self,
        db: DatabaseConnection,
        schema_name: str = "public",
        allowed_tables: Iterable[str] | None = DEFAULT_ALLOWED_SQL_TABLES,
        cache_ttl_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        cleaned_schema = (schema_name or "").strip()
        folded_schema = cleaned_schema.lower()
        if (
            not cleaned_schema
            or folded_schema in DISALLOWED_SQL_SCHEMAS
            or folded_schema.startswith("pg_temp")
        ):
            raise ValueError(
                f"Disallowed or invalid schema name: {schema_name!r}."
            )

        tables = (
            DEFAULT_ALLOWED_SQL_TABLES
            if allowed_tables is None
            else frozenset(str(name).strip() for name in allowed_tables if str(name).strip())
        )
        if not tables:
            raise ValueError("allowed_tables must not be empty.")

        self.db = db
        self.schema_name = cleaned_schema
        self.allowed_tables = tables
        self.cache_ttl_seconds = _parse_cache_ttl(cache_ttl_seconds)
        self._clock = clock
        self._cache_lock = threading.Lock()
        self._cache: _CachedSchemaEntry | None = None

    def _filter_tables(self, rows: list[Any]) -> list[str]:
        return [
            row[0] for row in rows
            if row[0] in self.allowed_tables
        ]

    def _filter_columns(self, rows: list[Any]) -> list[Any]:
        return [
            row for row in rows
            if row[0] in self.allowed_tables
        ]

    def _filter_primary_keys(self, rows: list[Any]) -> list[Any]:
        return [
            row for row in rows
            if row[0] in self.allowed_tables
        ]

    def _filter_foreign_keys(self, rows: list[Any]) -> list[Any]:
        return [
            row for row in rows
            if row[0] in self.allowed_tables
            and row[2] in self.allowed_tables
        ]

    def _fetch_tables(self, cursor) -> list[str]:
        cursor.execute(self._TABLES_QUERY, (self.schema_name,))
        return self._filter_tables(cursor.fetchall())

    def _fetch_columns(self, cursor) -> list[Any]:
        cursor.execute(self._COLUMNS_QUERY, (self.schema_name,))
        return self._filter_columns(cursor.fetchall())

    def _fetch_primary_keys(self, cursor) -> list[Any]:
        cursor.execute(self._PRIMARY_KEYS_QUERY, (self.schema_name,))
        return self._filter_primary_keys(cursor.fetchall())

    def _fetch_foreign_keys(self, cursor) -> list[Any]:
        cursor.execute(self._FOREIGN_KEYS_QUERY, (self.schema_name,))
        return self._filter_foreign_keys(cursor.fetchall())

    def get_tables(self) -> list[str]:
        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                return self._fetch_tables(cursor)

    def get_columns(self) -> list[Any]:
        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                return self._fetch_columns(cursor)

    def get_primary_keys(self) -> list[Any]:
        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                return self._fetch_primary_keys(cursor)

    def get_foreign_keys(self) -> list[Any]:
        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                return self._fetch_foreign_keys(cursor)

    @staticmethod
    def _clone_schema(schema: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema": schema["schema"],
            "allowed_tables": list(schema["allowed_tables"]),
            "tables": list(schema["tables"]),
            "columns": list(schema["columns"]),
            "primary_keys": list(schema["primary_keys"]),
            "foreign_keys": list(schema["foreign_keys"]),
        }

    def _fetch_schema_single_connection(self) -> dict[str, Any]:
        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                tables = self._fetch_tables(cursor)
                columns = self._fetch_columns(cursor)
                primary_keys = self._fetch_primary_keys(cursor)
                foreign_keys = self._fetch_foreign_keys(cursor)

        return {
            "schema": self.schema_name,
            "allowed_tables": sorted(self.allowed_tables),
            "tables": tables,
            "columns": columns,
            "primary_keys": primary_keys,
            "foreign_keys": foreign_keys,
        }

    def invalidate_cache(self) -> None:
        """Clear cached schema metadata so the next inspection queries PostgreSQL."""
        with self._cache_lock:
            self._cache = None

    def refresh_schema(self) -> dict[str, Any]:
        """Bypass cache and inspect fresh allowlisted schema metadata."""
        return self.get_schema(force_refresh=True)

    def get_schema(self, force_refresh: bool = False) -> dict[str, Any]:
        """Return allowlisted database schema metadata using one pooled connection."""
        with self._cache_lock:
            now = self._clock()
            if (
                not force_refresh
                and self.cache_ttl_seconds > 0
                and self._cache is not None
                and now < self._cache.expires_at
            ):
                return self._clone_schema(self._cache.schema)

            schema = self._fetch_schema_single_connection()
            if self.cache_ttl_seconds > 0:
                self._cache = _CachedSchemaEntry(
                    schema=self._clone_schema(schema),
                    formatted_schemas={},
                    expires_at=self._clock() + self.cache_ttl_seconds,
                )
            else:
                self._cache = None

            return self._clone_schema(schema)

    def get_schema_with_formatted(
        self,
        formatter: Any,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], str]:
        """Return (schema, formatted_schema) in one connection or cache hit."""
        formatter_key = id(formatter)
        with self._cache_lock:
            now = self._clock()
            if (
                not force_refresh
                and self.cache_ttl_seconds > 0
                and self._cache is not None
                and now < self._cache.expires_at
            ):
                cloned = self._clone_schema(self._cache.schema)
                cached_text = self._cache.formatted_schemas.get(formatter_key)
                if cached_text is None:
                    cached_text = formatter.format_schema(cloned)
                    self._cache.formatted_schemas[formatter_key] = cached_text
                return cloned, cached_text

            schema = self._fetch_schema_single_connection()
            formatted = formatter.format_schema(self._clone_schema(schema))
            if self.cache_ttl_seconds > 0:
                self._cache = _CachedSchemaEntry(
                    schema=self._clone_schema(schema),
                    formatted_schemas={formatter_key: formatted},
                    expires_at=self._clock() + self.cache_ttl_seconds,
                )
            else:
                self._cache = None

            return self._clone_schema(schema), formatted

    def get_formatted_schema(
        self,
        formatter: Any,
        force_refresh: bool = False,
    ) -> str:
        """Return formatted allowlisted schema text using the TTL metadata cache."""
        _, formatted = self.get_schema_with_formatted(
            formatter, force_refresh=force_refresh
        )
        return formatted
