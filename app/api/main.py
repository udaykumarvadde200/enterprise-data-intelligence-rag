
from contextlib import asynccontextmanager
import inspect
from pathlib import Path
import os
import re
from threading import Lock
from typing import Any
import logging

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

load_dotenv(override=True)

from app.auth.jwt_auth import (
    AuthenticatedUser,
    VALID_ROLES,
    auth_required,
    create_access_token,
    get_current_user,
)
from app.auth.rbac import roles_for_document
from app.auth.supabase_auth import (
    build_google_oauth_url,
    is_supabase_configured,
    supabase_password_login,
    supabase_password_signup,
    verify_supabase_token,
)
from app.auth.user_store import UserStore
from app.graph.workflow import EnterpriseWorkflow
from app.ingestion.document_loader import DocumentLoader


logger = logging.getLogger(__name__)

workflow = EnterpriseWorkflow()
user_store = UserStore(workflow.app_db)
workflow_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize PostgreSQL memory and connection pools on startup/shutdown."""
    try:
        workflow.long_term_memory.initialize()
        workflow.initialize_databases()
    except Exception:
        logger.exception(
            "Database initialization failed. "
            "API startup aborted."
        )
        workflow.close()
        raise

    try:
        yield
    finally:
        workflow.close()


app = FastAPI(
    title="Enterprise Knowledge Intelligence API",
    description="Ask questions across enterprise documents and structured data.",
    version="0.1.0",
    lifespan=lifespan,
)


DOCUMENTS_DIR = Path("data/documents")
SUPPORTED_EXTENSIONS = DocumentLoader.SUPPORTED_EXTENSIONS
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MiB
SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.:@-]{1,128}$")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    thread_id: str = Field(default="default", min_length=1, max_length=128)
    user_id: str = Field(default="local-user", min_length=1, max_length=128)


class AskResponse(BaseModel):
    answer: str
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class TokenRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    role: str = Field(default="analyst", min_length=1, max_length=32)


class LoginRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


class RegisterRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=8, max_length=256)


class CreateUserRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=8, max_length=256)
    role: str = Field(default="viewer", min_length=1, max_length=32)


class SupabaseAuthRequest(BaseModel):
    email: str = Field(min_length=3, max_length=256)
    password: str = Field(min_length=6, max_length=256)


class SupabaseSessionRequest(BaseModel):
    access_token: str = Field(min_length=10, max_length=8192)


def _supported_extensions_message() -> str:
    extensions = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    return f"Supported file types: {extensions}."


@app.get("/health")
def health() -> dict[str, str]:
    """Check whether the API process is responding."""
    return {"status": "ok"}


@app.get("/auth/config")
def auth_config() -> dict[str, Any]:
    """Expose non-secret auth capabilities for the frontend."""
    sb_enabled = is_supabase_configured()
    return {
        "auth_required": auth_required(),
        "supabase_enabled": sb_enabled,
        "google_oauth_url": build_google_oauth_url() if sb_enabled else None,
    }


@app.post("/auth/supabase/login")
def supabase_login(request: SupabaseAuthRequest) -> dict[str, str]:
    """Sign in with email & password via Supabase Auth."""
    if not is_supabase_configured():
        raise HTTPException(
            status_code=503,
            detail="Supabase Auth is not configured on the server.",
        )
    try:
        return supabase_password_login(request.email, request.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.post("/auth/supabase/signup")
def supabase_signup(request: SupabaseAuthRequest) -> dict[str, Any]:
    """Register with email & password via Supabase Auth."""
    if not is_supabase_configured():
        raise HTTPException(
            status_code=503,
            detail="Supabase Auth is not configured on the server.",
        )
    try:
        return supabase_password_signup(request.email, request.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/auth/supabase/session")
def supabase_session(request: SupabaseSessionRequest) -> dict[str, str]:
    """Verify a Supabase OAuth access token (e.g., Google/Gmail sign-in)."""
    if not is_supabase_configured():
        raise HTTPException(
            status_code=503,
            detail="Supabase Auth is not configured on the server.",
        )
    try:
        sb_user = verify_supabase_token(request.access_token.strip())
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    return {
        "access_token": request.access_token.strip(),
        "token_type": "bearer",
        "user_id": sb_user.user_id,
        "role": sb_user.role,
    }


@app.post("/auth/register")
def register_user(request: RegisterRequest) -> dict[str, str]:
    """Create a new user account (first user becomes admin, others viewer)."""
    user_id = request.user_id.strip()
    if not user_id or not SAFE_IDENTIFIER_RE.fullmatch(user_id):
        raise HTTPException(
            status_code=422,
            detail=(
                "User ID must be 1-128 characters using letters, numbers, "
                "or _ . : @ -."
            ),
        )
    try:
        record = user_store.register_user(user_id, request.password)
    except ValueError as exc:
        message = str(exc)
        status = 409 if "already exists" in message else 422
        raise HTTPException(status_code=status, detail=message) from exc

    token = create_access_token(user_id=record.user_id, role=record.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": record.user_id,
        "role": record.role,
    }


@app.post("/auth/login")
def login_user(request: LoginRequest) -> dict[str, str]:
    """Authenticate a user against app_internal.users and issue a JWT."""
    user_id = request.user_id.strip()
    record = user_store.authenticate(user_id, request.password)
    if record is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid user ID or password.",
        )

    token = create_access_token(user_id=record.user_id, role=record.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": record.user_id,
        "role": record.role,
    }


@app.post("/auth/users")
def admin_create_user(
    request: CreateUserRequest,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, str]:
    """Admin-only endpoint to provision users with specific RBAC roles."""
    if user.role != "admin":
        raise HTTPException(
            status_code=403,
            detail="Only admin users may provision accounts with custom roles.",
        )

    user_id = request.user_id.strip()
    role = request.role.strip().lower()
    if not user_id or not SAFE_IDENTIFIER_RE.fullmatch(user_id):
        raise HTTPException(
            status_code=422,
            detail=(
                "User ID must be 1-128 characters using letters, numbers, "
                "or _ . : @ -."
            ),
        )
    try:
        record = user_store.create_user(user_id, request.password, role=role)
    except ValueError as exc:
        message = str(exc)
        status = 409 if "already exists" in message else 422
        raise HTTPException(status_code=status, detail=message) from exc

    return {
        "status": "created",
        "user_id": record.user_id,
        "role": record.role,
    }


@app.post("/auth/token")
def issue_dev_token(request: TokenRequest) -> dict[str, str]:
    """Issue a signed HS256 Bearer token when ALLOW_DEV_TOKEN_ISSUE=true."""
    allow_issue = (
        os.getenv("ALLOW_DEV_TOKEN_ISSUE", "false").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    if not allow_issue:
        raise HTTPException(
            status_code=403,
            detail="Token issuance is disabled in this environment.",
        )

    user_id = request.user_id.strip()
    role = request.role.strip().lower()

    if not user_id or not SAFE_IDENTIFIER_RE.fullmatch(user_id):
        raise HTTPException(
            status_code=422,
            detail=(
                "User ID must be 1-128 characters using letters, numbers, "
                "or _ . : @ -."
            ),
        )
    if role not in VALID_ROLES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported role '{role}'.",
        )

    token = create_access_token(user_id=user_id, role=role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": user_id,
        "role": role,
    }


@app.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    user: AuthenticatedUser = Depends(get_current_user),
) -> AskResponse:
    """Route a question to SQL, document RAG, or both."""
    question = request.question.strip()
    thread_id = request.thread_id.strip()
    user_id = user.user_id if user.authenticated else request.user_id.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question must not be empty.",
        )

    if not thread_id or not SAFE_IDENTIFIER_RE.fullmatch(thread_id):
        raise HTTPException(
            status_code=422,
            detail=(
                "Thread ID must be 1-128 characters using letters, numbers, "
                "or _ . : @ -."
            ),
        )

    if not user_id or not SAFE_IDENTIFIER_RE.fullmatch(user_id):
        raise HTTPException(
            status_code=422,
            detail=(
                "User ID must be 1-128 characters using letters, numbers, "
                "or _ . : @ -."
            ),
        )

    try:
        with workflow_lock:
            ask_kwargs: dict[str, Any] = {
                "thread_id": thread_id,
                "user_id": user_id,
            }
            ask_params = inspect.signature(workflow.ask).parameters.values()
            if any(
                param.name == "user_role"
                or param.kind == inspect.Parameter.VAR_KEYWORD
                for param in ask_params
            ):
                ask_kwargs["user_role"] = user.role
            output = workflow.ask(
                question,
                **ask_kwargs,
            )

        return AskResponse(
            answer=output.get("answer", "No answer was returned."),
            result=output.get("result", {}),
            error=output.get("error"),
        )
    except Exception as exc:
        logger.exception("Question processing failed.")
        raise HTTPException(
            status_code=500,
            detail="The question could not be processed.",
        ) from exc


@app.get("/documents")
def list_documents(
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    """List supported files currently stored in the document directory."""
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    documents = []
    for path in sorted(DOCUMENTS_DIR.rglob("*")):
        if not (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ):
            continue
        filename = path.relative_to(DOCUMENTS_DIR).as_posix()
        allowed_roles = roles_for_document(filename)
        if user.role != "admin" and user.role not in allowed_roles:
            continue
        documents.append(
            {
                "filename": filename,
                "size_bytes": path.stat().st_size,
                "allowed_roles": list(allowed_roles),
            }
        )

    return {"count": len(documents), "documents": documents}


@app.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, Any]:
    """Save a supported document and invalidate the cached RAG service."""
    if user.authenticated and user.role not in {"admin", "analyst"}:
        raise HTTPException(
            status_code=403,
            detail="Only admin or analyst roles may upload documents.",
        )
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    # Strip Windows- or Unix-style directory components.
    filename = file.filename.replace("\\", "/").split("/")[-1].strip()

    if not filename or filename in {".", ".."}:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported file type. "
                f"{_supported_extensions_message()}"
            ),
        )

    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 15 MiB upload limit.",
        )

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    destination = DOCUMENTS_DIR / filename
    if destination.resolve().parent != DOCUMENTS_DIR.resolve():
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    # Exclusive creation prevents accidental overwrites.
    try:
        with destination.open("xb") as destination_file:
            destination_file.write(contents)
    except FileExistsError as exc:
        raise HTTPException(
            status_code=409,
            detail="A document with that filename already exists.",
        ) from exc

    # The next document question will rebuild the cached RAG service.
    with workflow_lock:
        workflow.refresh_documents()

    return {
        "status": "uploaded",
        "filename": filename,
        "size_bytes": len(contents),
        "message": (
            "Saved successfully. The document index will refresh "
            "on the next question."
        ),
    }
