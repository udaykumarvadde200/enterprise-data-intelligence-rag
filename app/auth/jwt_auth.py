import base64
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import time

from fastapi import Header, HTTPException


VALID_ROLES = frozenset({"admin", "analyst", "hr", "finance", "viewer"})
_DEV_FALLBACK_SECRET = "local-dev-insecure-jwt-secret-change-in-env"


@dataclass(frozen=True)
class AuthenticatedUser:
    """Verified caller identity and RBAC role extracted from JWT."""

    user_id: str
    role: str
    authenticated: bool = True


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def auth_required() -> bool:
    raw = os.getenv("AUTH_REQUIRED", "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _resolve_jwt_secret(secret: str | None = None) -> str:
    if secret is not None:
        cleaned = secret.strip()
        if not cleaned:
            raise ValueError("JWT secret must not be empty.")
        return cleaned

    env_secret = os.getenv("JWT_SECRET", "").strip()
    if env_secret:
        return env_secret

    if auth_required():
        raise RuntimeError(
            "JWT_SECRET must be set when AUTH_REQUIRED=true."
        )
    return _DEV_FALLBACK_SECRET


def create_access_token(
    user_id: str,
    role: str,
    secret: str | None = None,
    expires_in_seconds: int = 3600,
) -> str:
    """Create an HS256-signed JWT carrying user_id (sub) and RBAC role."""
    cleaned_uid = user_id.strip()
    cleaned_role = role.strip().lower()
    if not cleaned_uid:
        raise ValueError("user_id must not be empty.")
    if cleaned_role not in VALID_ROLES:
        raise ValueError(
            f"Unsupported role {role!r}. Expected one of {sorted(VALID_ROLES)}."
        )
    if expires_in_seconds <= 0:
        raise ValueError("expires_in_seconds must be positive.")

    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": cleaned_uid,
        "role": cleaned_role,
        "iat": now,
        "exp": now + expires_in_seconds,
    }
    signing_input = (
        f"{_b64url_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))}."
        f"{_b64url_encode(json.dumps(payload, separators=(',', ':')).encode('utf-8'))}"
    )
    key = _resolve_jwt_secret(secret).encode("utf-8")
    sig = hmac.new(key, signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url_encode(sig)}"


def verify_access_token(
    token: str,
    secret: str | None = None,
) -> AuthenticatedUser:
    """Verify an HS256 JWT signature, expiry, subject, and role."""
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT.")

    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        actual_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise ValueError("Invalid JWT encoding.") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise ValueError("Unsupported JWT algorithm.")

    key = _resolve_jwt_secret(secret).encode("utf-8")
    expected_sig = hmac.new(key, signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise ValueError("Invalid JWT signature.")

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or time.time() >= float(exp):
        raise ValueError("JWT has expired.")

    user_id = str(payload.get("sub", "")).strip()
    role = str(payload.get("role", "")).strip().lower()
    if not user_id or role not in VALID_ROLES:
        raise ValueError("JWT missing valid sub or role.")

    return AuthenticatedUser(user_id=user_id, role=role, authenticated=True)


def get_current_user(
    authorization: str | None = Header(default=None),
) -> AuthenticatedUser:
    """
    FastAPI dependency resolving the caller from a Bearer JWT.

    When AUTH_REQUIRED=false and no Authorization header is supplied, returns
    the local demo admin identity for backwards compatibility. When a Bearer
    token is supplied (or AUTH_REQUIRED=true), strict JWT verification applies.
    """
    if not authorization:
        if auth_required():
            raise HTTPException(
                status_code=401,
                detail="Authorization Bearer token required.",
            )
        return AuthenticatedUser(
            user_id="local-user",
            role="admin",
            authenticated=False,
        )

    scheme, _, token = authorization.strip().partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=401,
            detail="Authorization header must use Bearer <token>.",
        )

    cleaned_token = token.strip()
    try:
        return verify_access_token(cleaned_token)
    except ValueError as exc:
        from app.auth.supabase_auth import (
            is_supabase_configured,
            verify_supabase_token,
        )

        if is_supabase_configured():
            try:
                sb_user = verify_supabase_token(cleaned_token)
                return AuthenticatedUser(
                    user_id=sb_user.user_id,
                    role=sb_user.role,
                    authenticated=True,
                )
            except ValueError as sb_exc:
                raise HTTPException(
                    status_code=401,
                    detail=str(sb_exc),
                ) from sb_exc
        raise HTTPException(status_code=401, detail=str(exc)) from exc
