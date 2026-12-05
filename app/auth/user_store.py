from dataclasses import dataclass
import hashlib
import hmac
import secrets

from app.auth.jwt_auth import VALID_ROLES
from app.db.connection import DatabaseConnection


_PBKDF2_ITERATIONS = 200_000


@dataclass(frozen=True)
class UserRecord:
    """Persisted user account record."""

    user_id: str
    role: str
    is_active: bool = True


def hash_password(password: str) -> str:
    """Hash a plaintext password using salted PBKDF2-HMAC-SHA256."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("ascii"),
        _PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, raw_iters, salt, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(raw_iters)
    except (ValueError, TypeError):
        return False

    actual_hex = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("ascii"),
        iterations,
    ).hex()
    return hmac.compare_digest(actual_hex, expected_hex)


class UserStore:
    """Manage user credentials and roles in app_internal.users."""

    def __init__(self, db: DatabaseConnection) -> None:
        self.db = db

    def count_users(self) -> int:
        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM app_internal.users;")
                row = cur.fetchone()
        return int(row[0]) if row else 0

    def create_user(
        self,
        user_id: str,
        password: str,
        role: str = "viewer",
    ) -> UserRecord:
        cleaned_uid = user_id.strip()
        cleaned_role = role.strip().lower()
        if not cleaned_uid:
            raise ValueError("User ID must not be empty.")
        if cleaned_role not in VALID_ROLES:
            raise ValueError(f"Unsupported role '{role}'.")

        pw_hash = hash_password(password)
        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM app_internal.users WHERE user_id = %s;",
                    (cleaned_uid,),
                )
                if cur.fetchone() is not None:
                    raise ValueError(f"User '{cleaned_uid}' already exists.")
                cur.execute(
                    """
                    INSERT INTO app_internal.users (user_id, password_hash, role)
                    VALUES (%s, %s, %s);
                    """,
                    (cleaned_uid, pw_hash, cleaned_role),
                )
            conn.commit()
        return UserRecord(user_id=cleaned_uid, role=cleaned_role, is_active=True)

    def register_user(self, user_id: str, password: str) -> UserRecord:
        """Self-register a user; the very first user becomes admin, others viewer."""
        role = "admin" if self.count_users() == 0 else "viewer"
        return self.create_user(user_id=user_id, password=password, role=role)

    def authenticate(self, user_id: str, password: str) -> UserRecord | None:
        cleaned_uid = user_id.strip()
        if not cleaned_uid or not password:
            return None

        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT user_id, password_hash, role, is_active
                    FROM app_internal.users
                    WHERE user_id = %s;
                    """,
                    (cleaned_uid,),
                )
                row = cur.fetchone()

        if row is None:
            return None
        uid, pw_hash, role, is_active = row
        if not is_active or not verify_password(password, pw_hash):
            return None
        return UserRecord(user_id=uid, role=role, is_active=bool(is_active))
