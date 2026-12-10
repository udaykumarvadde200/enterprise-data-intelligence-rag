import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
from uuid import uuid4

import psycopg
import pytest


def find_pg_bin_dir() -> Path | None:
    configured = os.getenv("POSTGRES_BIN_DIR")
    if configured:
        candidate = Path(configured)
        if (candidate / "initdb.exe").is_file() or (candidate / "initdb").is_file():
            return candidate

    pg_ctl = shutil.which("pg_ctl")
    initdb = shutil.which("initdb")
    if pg_ctl and initdb:
        return Path(pg_ctl).parent

    win_base = Path(r"C:\Program Files\PostgreSQL")
    if win_base.is_dir():
        for version_dir in sorted(win_base.iterdir(), reverse=True):
            bin_dir = version_dir / "bin"
            if (bin_dir / "initdb.exe").is_file() and (bin_dir / "pg_ctl.exe").is_file():
                return bin_dir

    return None


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def create_test_database(server: dict, prefix: str = "rag_test_") -> str:
    dbname = f"{prefix}{uuid4().hex[:10]}"
    with psycopg.connect(
        host=server["host"],
        port=server["port"],
        dbname=server["admin_db"],
        user=server["admin_user"],
        password=server["admin_password"],
        autocommit=True,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(f'CREATE DATABASE "{dbname}";')
    return dbname


def drop_test_database(server: dict, dbname: str) -> None:
    if server.get("ephemeral"):
        return
    with psycopg.connect(
        host=server["host"],
        port=server["port"],
        dbname=server["admin_db"],
        user=server["admin_user"],
        password=server["admin_password"],
        autocommit=True,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT pg_terminate_backend(pid)
                FROM pg_stat_activity
                WHERE datname = %s AND pid <> pg_backend_pid();
                """,
                (dbname,),
            )
            cur.execute(f'DROP DATABASE IF EXISTS "{dbname}";')


@pytest.fixture(scope="module")
def real_postgres_server():
    """
    Provide an isolated PostgreSQL server for integration testing.

    Skips unless RUN_POSTGRES_INTEGRATION=1. Prefers booting an isolated
    ephemeral cluster via local PostgreSQL binaries even if `.env` defines
    POSTGRES_HOST/POSTGRES_PORT for the dev database, unless
    POSTGRES_USE_EXTERNAL=1 is explicitly set.
    """
    if os.getenv("RUN_POSTGRES_INTEGRATION") != "1":
        pytest.skip(
            "Set RUN_POSTGRES_INTEGRATION=1 to run real PostgreSQL integration tests."
        )

    use_external = os.getenv("POSTGRES_USE_EXTERNAL") == "1"
    pg_bin = None if use_external else find_pg_bin_dir()

    if pg_bin is None:
        if os.getenv("POSTGRES_HOST") and os.getenv("POSTGRES_PORT"):
            yield {
                "host": os.environ["POSTGRES_HOST"],
                "port": int(os.environ["POSTGRES_PORT"]),
                "admin_user": os.environ["POSTGRES_USER"],
                "admin_password": os.environ["POSTGRES_PASSWORD"],
                "admin_db": os.environ["POSTGRES_DB"],
                "ephemeral": False,
            }
            return
        pytest.skip(
            "PostgreSQL binaries not found and POSTGRES_HOST/POSTGRES_PORT not set."
        )

    suffix = ".exe" if os.name == "nt" else ""
    initdb_bin = str(pg_bin / f"initdb{suffix}")
    pg_ctl_bin = str(pg_bin / f"pg_ctl{suffix}")

    with tempfile.TemporaryDirectory(prefix="pg_int_cluster_") as tmp_dir:
        root = Path(tmp_dir)
        data_dir = root / "data"
        log_file = root / "postgres.log"
        pw_file = root / "pw.txt"
        ctl_out = root / "pg_ctl.out"
        admin_pw = "pg_int_admin_pw"
        pw_file.write_text(admin_pw, encoding="utf-8")

        init_res = subprocess.run(
            [
                initdb_bin,
                "-D",
                str(data_dir),
                "-U",
                "postgres",
                "--auth=scram-sha-256",
                f"--pwfile={pw_file}",
                "-E",
                "UTF8",
                "--no-sync",
            ],
            input="",
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if init_res.returncode != 0:
            pytest.fail(f"initdb failed:\n{init_res.stdout}\n{init_res.stderr}")

        port = free_port()
        with ctl_out.open("w", encoding="utf-8") as out_handle:
            start_res = subprocess.run(
                [
                    pg_ctl_bin,
                    "-D",
                    str(data_dir),
                    "-l",
                    str(log_file),
                    "-o",
                    f"-p {port} -h 127.0.0.1",
                    "-w",
                    "start",
                ],
                stdout=out_handle,
                stderr=subprocess.STDOUT,
                timeout=60,
                check=False,
            )
        if start_res.returncode != 0:
            details = ctl_out.read_text(errors="replace")
            pg_log = log_file.read_text(errors="replace") if log_file.exists() else ""
            pytest.fail(f"pg_ctl start failed:\n{details}\n{pg_log}")

        try:
            yield {
                "host": "127.0.0.1",
                "port": port,
                "admin_user": "postgres",
                "admin_password": admin_pw,
                "admin_db": "postgres",
                "ephemeral": True,
            }
        finally:
            subprocess.run(
                [pg_ctl_bin, "-D", str(data_dir), "-m", "immediate", "stop"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=False,
            )


@pytest.fixture(autouse=True)
def _disable_langsmith_in_tests(monkeypatch):
    """Ensure tests never send traces or feedback to LangSmith unless explicitly enabled."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
