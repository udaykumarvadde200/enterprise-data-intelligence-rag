from dataclasses import dataclass
import os
from typing import Any
from urllib.parse import urlencode

import requests

from app.auth.jwt_auth import VALID_ROLES, verify_access_token


@dataclass(frozen=True)
class SupabaseUser:
    """Verified user identity returned by Supabase Auth."""

    user_id: str
    email: str | None
    role: str


def supabase_url() -> str:
    return os.getenv("SUPABASE_URL", "").strip().rstrip("/")


def supabase_anon_key() -> str:
    return os.getenv("SUPABASE_ANON_KEY", "").strip()


def supabase_jwt_secret() -> str:
    return os.getenv("SUPABASE_JWT_SECRET", "").strip()


def supabase_default_role() -> str:
    role = os.getenv("SUPABASE_DEFAULT_ROLE", "analyst").strip().lower()
    return role if role in VALID_ROLES else "viewer"


def is_supabase_configured() -> bool:
    return bool(supabase_url() and supabase_anon_key())


def build_google_oauth_url(redirect_to: str | None = None) -> str:
    """Build the Supabase GoTrue Google OAuth authorization URL."""
    base = supabase_url()
    if not base:
        raise RuntimeError("SUPABASE_URL is not configured.")
    target = (
        redirect_to
        or os.getenv("STREAMLIT_APP_URL", "http://127.0.0.1:8501").strip()
    )
    query = urlencode({"provider": "google", "redirect_to": target})
    return f"{base}/auth/v1/authorize?{query}"


def _extract_role(payload: dict[str, Any]) -> str:
    app_meta = payload.get("app_metadata")
    if isinstance(app_meta, dict):
        raw_role = str(app_meta.get("role", "")).strip().lower()
        if raw_role in VALID_ROLES:
            return raw_role

    user_meta = payload.get("user_metadata")
    if isinstance(user_meta, dict):
        raw_role = str(user_meta.get("role", "")).strip().lower()
        if raw_role in VALID_ROLES:
            return raw_role

    return supabase_default_role()


def verify_supabase_token(token: str) -> SupabaseUser:
    """Verify a Supabase access token via SUPABASE_JWT_SECRET or /auth/v1/user."""
    jwt_secret = supabase_jwt_secret()
    if jwt_secret:
        try:
            verified = verify_access_token(token, secret=jwt_secret)
            return SupabaseUser(
                user_id=verified.user_id,
                email=verified.user_id if "@" in verified.user_id else None,
                role=verified.role,
            )
        except ValueError:
            pass

    base = supabase_url()
    anon_key = supabase_anon_key()
    if not base or not anon_key:
        raise ValueError("Supabase Auth is not configured.")

    try:
        response = requests.get(
            f"{base}/auth/v1/user",
            headers={
                "Authorization": f"Bearer {token}",
                "apikey": anon_key,
            },
            timeout=10,
        )
    except requests.RequestException as exc:
        raise ValueError("Failed to contact Supabase Auth.") from exc

    if response.status_code != 200:
        raise ValueError("Invalid or expired Supabase token.")

    data = response.json()
    email = data.get("email")
    uid = str(email or data.get("id") or "").strip()
    if not uid:
        raise ValueError("Supabase user response missing identity.")

    return SupabaseUser(
        user_id=uid,
        email=str(email) if email else None,
        role=_extract_role(data),
    )


def supabase_password_login(email: str, password: str) -> dict[str, str]:
    """Authenticate email + password against Supabase GoTrue."""
    base = supabase_url()
    anon_key = supabase_anon_key()
    if not base or not anon_key:
        raise RuntimeError("Supabase Auth is not configured.")

    response = requests.post(
        f"{base}/auth/v1/token?grant_type=password",
        headers={
            "apikey": anon_key,
            "Content-Type": "application/json",
        },
        json={"email": email.strip(), "password": password},
        timeout=15,
    )
    if response.status_code != 200:
        detail = "Invalid Supabase email or password."
        try:
            err = response.json()
            detail = str(err.get("error_description") or err.get("msg") or detail)
        except ValueError:
            pass
        raise ValueError(detail)

    data = response.json()
    access_token = str(data.get("access_token", "")).strip()
    if not access_token:
        raise ValueError("Supabase did not return an access token.")

    user_obj = data.get("user") if isinstance(data.get("user"), dict) else {}
    user_id = str(user_obj.get("email") or user_obj.get("id") or email.strip())
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user_id": user_id,
        "role": _extract_role(user_obj),
    }


def supabase_password_signup(email: str, password: str) -> dict[str, Any]:
    """Register an email + password user in Supabase GoTrue."""
    base = supabase_url()
    anon_key = supabase_anon_key()
    if not base or not anon_key:
        raise RuntimeError("Supabase Auth is not configured.")

    response = requests.post(
        f"{base}/auth/v1/signup",
        headers={
            "apikey": anon_key,
            "Content-Type": "application/json",
        },
        json={"email": email.strip(), "password": password},
        timeout=15,
    )
    if response.status_code not in {200, 201}:
        detail = "Supabase sign up failed."
        try:
            err = response.json()
            detail = str(err.get("error_description") or err.get("msg") or detail)
        except ValueError:
            pass
        raise ValueError(detail)

    data = response.json()
    access_token = str(data.get("access_token", "")).strip()
    user_obj = data.get("user") if isinstance(data.get("user"), dict) else data
    user_id = str(
        (user_obj or {}).get("email")
        or (user_obj or {}).get("id")
        or email.strip()
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user_id": user_id,
        "role": _extract_role(user_obj if isinstance(user_obj, dict) else {}),
        "confirmation_required": not bool(access_token),
    }
