from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
import threading
import weakref
from typing import Iterator

from dotenv import load_dotenv
import psycopg
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool, PoolTimeout

load_dotenv()

DEFAULT_POOL_MIN_SIZE = 1
DEFAULT_POOL_MAX_SIZE = 10
DEFAULT_POOL_TIMEOUT = 5.0
DEFAULT_CONNECT_TIMEOUT = 5


class DatabaseConfigurationError(ValueError):
    """Raised when required PostgreSQL configuration is missing or invalid."""


@dataclass(frozen=True)
class DatabaseSettings:
    """Validated PostgreSQL connection and pool configuration."""

    host: str
    port: int
    dbname: str
    user: str
    password: str
    readonly: bool
    min_size: int
    max_size: int
    timeout: float
    connect_timeout: int

    def make_conninfo(self) -> str:
        return make_conninfo(
            host=self.host,
            port=self.port,
            dbname=self.dbname,
            user=self.user,
            password=self.password,
            connect_timeout=self.connect_timeout,
        )


def _close_pool_safely(pool: ConnectionPool) -> None:
    try:
        if not pool.closed:
            pool.close(timeout=2.0)
    except Exception:
        pass


def _clean_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped or None


def _parse_int_setting(
    name: str,
    override: int | str | None,
    *,
    default: int | None = None,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    raw = override if override is not None else os.getenv(name)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if default is not None:
            return default
        raise DatabaseConfigurationError(
            f"Missing required PostgreSQL configuration: {name}."
        )

    if isinstance(raw, bool):
        raise DatabaseConfigurationError(f"{name} must be an integer.")

    try:
        value = int(raw) if not isinstance(raw, int) else raw
    except (TypeError, ValueError) as exc:
        raise DatabaseConfigurationError(
            f"Invalid integer for {name}: {raw!r}."
        ) from exc

    if value < minimum or (maximum is not None and value > maximum):
        bounds = (
            f"between {minimum} and {maximum}"
            if maximum is not None
            else f">= {minimum}"
        )
        raise DatabaseConfigurationError(f"{name} must be {bounds}.")

    return value


def _parse_float_setting(
    name: str,
    override: float | str | None,
    *,
    default: float,
    minimum: float = 0.0,
    strictly_greater: bool = True,
) -> float:
    raw = override if override is not None else os.getenv(name)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default

    if isinstance(raw, bool):
        raise DatabaseConfigurationError(f"{name} must be a number.")

    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise DatabaseConfigurationError(
            f"Invalid number for {name}: {raw!r}."
        ) from exc

    too_small = value <= minimum if strictly_greater else value < minimum
    if not math.isfinite(value) or too_small:
        op = ">" if strictly_greater else ">="
        raise DatabaseConfigurationError(
            f"{name} must be a finite number {op} {minimum}."
        )

    return value


class DatabaseConnection:
    """Pooled PostgreSQL connection manager for app or read-only SQL roles."""

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int | str | None = None,
        dbname: str | None = None,
        user: str | None = None,
        password: str | None = None,
        readonly: bool = False,
        min_size: int | None = None,
        max_size: int | None = None,
        timeout: float | None = None,
        connect_timeout: int | None = None,
        validate_on_init: bool = False,
    ) -> None:
        self._host_override = host
        self._port_override = port
        self._dbname_override = dbname
        self._user_override = user
        self._password_override = password
        self.readonly = bool(readonly)
        self._min_size_override = min_size
        self._max_size_override = max_size
        self._timeout_override = timeout
        self._connect_timeout_override = connect_timeout

        self._pool_lock = threading.Lock()
        self._pool: ConnectionPool | None = None
        self._pool_finalizer: weakref.finalize | None = None
        self._thread_local = threading.local()

        if validate_on_init:
            self.validate_config()

    @classmethod
    def for_readonly(cls, **kwargs) -> "DatabaseConnection":
        """Create a connection pool manager using read-only SQL credentials."""
        kwargs["readonly"] = True
        return cls(**kwargs)

    def validate_config(self) -> DatabaseSettings:
        """Validate and return required PostgreSQL and pool settings."""
        user_env = (
            "POSTGRES_READONLY_USER" if self.readonly else "POSTGRES_USER"
        )
        password_env = (
            "POSTGRES_READONLY_PASSWORD"
            if self.readonly
            else "POSTGRES_PASSWORD"
        )

        raw_host = (
            self._host_override
            if self._host_override is not None
            else os.getenv("POSTGRES_HOST")
        )
        raw_dbname = (
            self._dbname_override
            if self._dbname_override is not None
            else os.getenv("POSTGRES_DB")
        )
        raw_user = (
            self._user_override
            if self._user_override is not None
            else os.getenv(user_env)
        )
        raw_password = (
            self._password_override
            if self._password_override is not None
            else os.getenv(password_env)
        )

        missing: list[str] = []
        host = _clean_str(raw_host)
        dbname = _clean_str(raw_dbname)
        user = _clean_str(raw_user)
        password = _clean_str(raw_password)

        if host is None:
            missing.append("POSTGRES_HOST")
        if (
            self._port_override is None
            and _clean_str(os.getenv("POSTGRES_PORT")) is None
        ):
            missing.append("POSTGRES_PORT")
        if dbname is None:
            missing.append("POSTGRES_DB")
        if user is None:
            missing.append(user_env)
        if password is None:
            missing.append(password_env)

        if missing:
            raise DatabaseConfigurationError(
                "Missing required PostgreSQL configuration: "
                + ", ".join(missing)
                + ". Configure these variables in `.env` or environment."
            )

        if self.readonly and self._user_override is None:
            app_user = _clean_str(os.getenv("POSTGRES_USER"))
            if app_user is not None and user == app_user:
                raise DatabaseConfigurationError(
                    "POSTGRES_READONLY_USER must be a separate least-privilege "
                    "PostgreSQL role and must not match POSTGRES_USER."
                )

        resolved_port = _parse_int_setting(
            "POSTGRES_PORT",
            self._port_override,
            minimum=1,
            maximum=65535,
        )
        resolved_min_size = _parse_int_setting(
            "POSTGRES_POOL_MIN_SIZE",
            self._min_size_override,
            default=DEFAULT_POOL_MIN_SIZE,
            minimum=0,
        )
        resolved_max_size = _parse_int_setting(
            "POSTGRES_POOL_MAX_SIZE",
            self._max_size_override,
            default=DEFAULT_POOL_MAX_SIZE,
            minimum=1,
        )
        if resolved_max_size < resolved_min_size:
            raise DatabaseConfigurationError(
                "POSTGRES_POOL_MAX_SIZE must be >= POSTGRES_POOL_MIN_SIZE."
            )

        resolved_timeout = _parse_float_setting(
            "POSTGRES_POOL_TIMEOUT",
            self._timeout_override,
            default=DEFAULT_POOL_TIMEOUT,
            minimum=0.0,
            strictly_greater=True,
        )
        resolved_connect_timeout = _parse_int_setting(
            "POSTGRES_CONNECT_TIMEOUT",
            self._connect_timeout_override,
            default=DEFAULT_CONNECT_TIMEOUT,
            minimum=1,
        )

        return DatabaseSettings(
            host=host,
            port=resolved_port,
            dbname=dbname,
            user=user,
            password=password,
            readonly=self.readonly,
            min_size=resolved_min_size,
            max_size=resolved_max_size,
            timeout=resolved_timeout,
            connect_timeout=resolved_connect_timeout,
        )

    @staticmethod
    def assert_distinct_roles(
        app_db: "DatabaseConnection",
        readonly_db: "DatabaseConnection",
    ) -> None:
        """Ensure app read/write and SQL read-only connections use distinct roles."""
        app_settings = app_db.validate_config()
        ro_settings = readonly_db.validate_config()

        same_target = (
            app_settings.host.lower() == ro_settings.host.lower()
            and app_settings.port == ro_settings.port
            and app_settings.dbname == ro_settings.dbname
        )
        if same_target and app_settings.user == ro_settings.user:
            raise DatabaseConfigurationError(
                "Application and read-only SQL database users must not be "
                "identical. Configure a separate least-privilege role for "
                "POSTGRES_READONLY_USER."
            )

    @property
    def connection_string(self) -> str:
        """Build a validated PostgreSQL conninfo string."""
        return self.validate_config().make_conninfo()

    @staticmethod
    def _probe_connection_error(
        settings: DatabaseSettings, conninfo: str
    ) -> str | None:
        """Probe once after pool open timeout to expose auth/host cause."""
        try:
            with psycopg.connect(
                conninfo,
                connect_timeout=min(settings.connect_timeout, 2),
            ):
                return None
        except Exception as probe_exc:
            msg = str(probe_exc).strip().splitlines()[0]
            if settings.password and settings.password in msg:
                msg = msg.replace(settings.password, "***")
            return msg

    @staticmethod
    def _configure_readonly_connection(conn: psycopg.Connection) -> None:
        conn.read_only = True

    @staticmethod
    def _reset_readonly_connection(conn: psycopg.Connection) -> None:
        if conn.read_only is not True:
            conn.read_only = True

    @staticmethod
    def _reset_readwrite_connection(conn: psycopg.Connection) -> None:
        if conn.read_only:
            conn.read_only = False

    def initialize_pool(self, wait: bool = True) -> ConnectionPool:
        """Create and open the bounded ConnectionPool if not already open."""
        with self._pool_lock:
            if self._pool is not None and not self._pool.closed:
                return self._pool

            settings = self.validate_config()
            conninfo = settings.make_conninfo()
            configure_cb = (
                self._configure_readonly_connection if self.readonly else None
            )
            reset_cb = (
                self._reset_readonly_connection
                if self.readonly
                else self._reset_readwrite_connection
            )

            pool = ConnectionPool(
                conninfo=conninfo,
                min_size=settings.min_size,
                max_size=settings.max_size,
                timeout=settings.timeout,
                open=False,
                configure=configure_cb,
                reset=reset_cb,
            )
            try:
                pool.open(wait=wait, timeout=settings.timeout)
            except PoolTimeout as exc:
                _close_pool_safely(pool)
                detail = self._probe_connection_error(settings, conninfo)
                role_kind = "read-only " if self.readonly else ""
                if detail:
                    raise RuntimeError(
                        f"PostgreSQL {role_kind}pool initialization failed "
                        f"for user {settings.user!r} on "
                        f"{settings.host}:{settings.port}/{settings.dbname}: "
                        f"{detail}"
                    ) from exc
                raise
            except Exception:
                _close_pool_safely(pool)
                raise

            self._pool = pool
            self._pool_finalizer = weakref.finalize(
                self, _close_pool_safely, pool
            )
            return pool

    @property
    def is_open(self) -> bool:
        return self._pool is not None and not self._pool.closed

    def get_pool_stats(self) -> dict[str, int] | None:
        """Return psycopg_pool runtime statistics when the pool is initialized."""
        if self._pool is None or self._pool.closed:
            return None
        return self._pool.get_stats()

    @contextmanager
    def connect(
        self, timeout: float | None = None
    ) -> Iterator[psycopg.Connection]:
        """Acquire a pooled PostgreSQL connection and return it on exit."""
        depth = getattr(self._thread_local, "depth", 0)
        if depth > 0:
            raise RuntimeError(
                "Nested database pool connection acquisition detected on the "
                "same thread. Reuse the already-acquired connection instead."
            )

        pool = self.initialize_pool(wait=True)
        effective_timeout = (
            timeout if timeout is not None else pool.timeout
        )

        self._thread_local.depth = depth + 1
        try:
            with pool.connection(timeout=effective_timeout) as connection:
                yield connection
        finally:
            self._thread_local.depth = max(
                0, getattr(self._thread_local, "depth", 1) - 1
            )

    def close(self, timeout: float = 5.0) -> None:
        """Close the underlying connection pool cleanly."""
        with self._pool_lock:
            pool = self._pool
            self._pool = None
            finalizer = self._pool_finalizer
            self._pool_finalizer = None

        if finalizer is not None:
            finalizer.detach()
        if pool is not None and not pool.closed:
            pool.close(timeout=timeout)

    def __enter__(self) -> "DatabaseConnection":
        self.initialize_pool(wait=True)
        return self

    def __exit__(self, *args) -> None:
        self.close()
