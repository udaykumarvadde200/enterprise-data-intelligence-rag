import argparse
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
import re
import sys

from app.db.connection import DatabaseConnection

logger = logging.getLogger(__name__)

DEFAULT_MIGRATIONS_DIR = (
    Path(__file__).resolve().parents[2] / "db" / "migrations"
)
MIGRATION_LOCK_ID = 8402195731  # Stable advisory lock key for migration runner
MIGRATION_FILENAME_RE = re.compile(r"^(\d+)[_-].+\.sql$")


@dataclass(frozen=True)
class MigrationFile:
    version: str
    filename: str
    checksum: str
    sql: str


def discover_migrations(
    migrations_dir: str | Path = DEFAULT_MIGRATIONS_DIR,
) -> list[MigrationFile]:
    """Load and sort versioned SQL migrations from `db/migrations/`."""
    directory = Path(migrations_dir)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Migrations directory not found: {directory.resolve()}"
        )

    migrations: list[MigrationFile] = []
    seen_versions: set[str] = set()

    for path in sorted(directory.glob("*.sql")):
        match = MIGRATION_FILENAME_RE.match(path.name)
        if not match:
            raise ValueError(
                f"Invalid migration filename {path.name!r}. "
                "Expected '<number>_description.sql'."
            )
        version = match.group(1)
        if version in seen_versions:
            raise ValueError(f"Duplicate migration version: {version}")
        seen_versions.add(version)

        raw_bytes = path.read_bytes()
        checksum = hashlib.sha256(raw_bytes).hexdigest()
        sql = raw_bytes.decode("utf-8-sig")
        if not sql.strip():
            raise ValueError(f"Migration file {path.name!r} is empty.")

        migrations.append(
            MigrationFile(
                version=version,
                filename=path.name,
                checksum=checksum,
                sql=sql,
            )
        )

    migrations.sort(key=lambda item: (int(item.version), item.filename))
    return migrations


class MigrationRunner:
    """Apply and track idempotent versioned SQL migrations in PostgreSQL."""

    def __init__(
        self,
        db: DatabaseConnection | None = None,
        migrations_dir: str | Path = DEFAULT_MIGRATIONS_DIR,
    ) -> None:
        self.db = db or DatabaseConnection()
        self.migrations_dir = Path(migrations_dir)

    @staticmethod
    def _ensure_tracking_table(cursor) -> None:
        cursor.execute("CREATE SCHEMA IF NOT EXISTS app_internal;")
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS app_internal.schema_migrations (
                version VARCHAR(64) PRIMARY KEY,
                filename VARCHAR(255) NOT NULL,
                checksum VARCHAR(64) NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )

    def get_applied_versions(self) -> dict[str, tuple[str, str]]:
        """Return applied migration versions mapped to (filename, checksum)."""
        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT to_regclass('app_internal.schema_migrations');"
                )
                exists = cursor.fetchone()[0]
                if exists is None:
                    return {}

                cursor.execute(
                    """
                    SELECT version, filename, checksum
                    FROM app_internal.schema_migrations
                    ORDER BY version;
                    """
                )
                return {
                    row[0]: (row[1], row[2])
                    for row in cursor.fetchall()
                }

    @staticmethod
    def _checksum_matches(
        migration: MigrationFile,
        recorded_checksum: str,
    ) -> bool:
        if recorded_checksum == migration.checksum:
            return True
        lf_sql = migration.sql.replace("\r\n", "\n")
        crlf_sql = lf_sql.replace("\n", "\r\n")
        return recorded_checksum in {
            hashlib.sha256(lf_sql.encode("utf-8")).hexdigest(),
            hashlib.sha256(crlf_sql.encode("utf-8")).hexdigest(),
        }

    def status(self) -> dict[str, list[str]]:
        """Return lists of applied and pending migration filenames."""
        migrations = discover_migrations(self.migrations_dir)
        applied = self.get_applied_versions()

        applied_files: list[str] = []
        pending_files: list[str] = []
        for migration in migrations:
            recorded = applied.get(migration.version)
            if recorded is None:
                pending_files.append(migration.filename)
            else:
                recorded_filename, recorded_checksum = recorded
                if not self._checksum_matches(migration, recorded_checksum):
                    raise ValueError(
                        f"Checksum mismatch for applied migration "
                        f"{migration.filename} (recorded as {recorded_filename})."
                    )
                applied_files.append(migration.filename)

        return {"applied": applied_files, "pending": pending_files}

    def apply_migrations(self) -> dict[str, list[str]]:
        """Apply all pending migrations atomically and return applied/skipped."""
        migrations = discover_migrations(self.migrations_dir)
        applied_files: list[str] = []
        skipped_files: list[str] = []

        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT pg_advisory_xact_lock(%s);",
                    (MIGRATION_LOCK_ID,),
                )
                self._ensure_tracking_table(cursor)

                cursor.execute(
                    """
                    SELECT version, filename, checksum
                    FROM app_internal.schema_migrations;
                    """
                )
                recorded = {
                    row[0]: (row[1], row[2])
                    for row in cursor.fetchall()
                }

                for migration in migrations:
                    existing = recorded.get(migration.version)
                    if existing is not None:
                        _, recorded_checksum = existing
                        if not self._checksum_matches(migration, recorded_checksum):
                            raise ValueError(
                                f"Checksum mismatch for already-applied "
                                f"migration {migration.filename}."
                            )
                        skipped_files.append(migration.filename)
                        continue

                    cursor.execute(migration.sql)
                    cursor.execute(
                        """
                        INSERT INTO app_internal.schema_migrations (
                            version, filename, checksum
                        )
                        VALUES (%s, %s, %s);
                        """,
                        (
                            migration.version,
                            migration.filename,
                            migration.checksum,
                        ),
                    )
                    applied_files.append(migration.filename)
                    logger.info("Applied migration: %s", migration.filename)

        return {"applied": applied_files, "skipped": skipped_files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply or inspect PostgreSQL schema migrations."
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show applied and pending migrations without making changes.",
    )
    args = parser.parse_args(argv)

    with DatabaseConnection() as db:
        runner = MigrationRunner(db=db)
        if args.status:
            state = runner.status()
            print("Applied:", state["applied"] or "(none)")
            print("Pending:", state["pending"] or "(none)")
            return 0

        result = runner.apply_migrations()
        print("Applied:", result["applied"] or "(none)")
        print("Skipped (already applied):", result["skipped"] or "(none)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
