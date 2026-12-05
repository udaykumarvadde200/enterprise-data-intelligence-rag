from typing import Iterable

from langchain_core.documents import Document


DEFAULT_PUBLIC_ROLES = ("admin", "analyst", "hr", "finance", "viewer")

_PREFIX_ROLE_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("hr_", ("admin", "hr")),
    ("fin_", ("admin", "finance")),
    ("sec_", ("admin", "analyst")),
    ("legal_", ("admin", "analyst")),
    ("ops_", DEFAULT_PUBLIC_ROLES),
    ("eng_", DEFAULT_PUBLIC_ROLES),
    ("prod_", DEFAULT_PUBLIC_ROLES),
    ("proj_", DEFAULT_PUBLIC_ROLES),
    ("support_", DEFAULT_PUBLIC_ROLES),
)


def roles_for_document(
    source_name: str,
    explicit_roles: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Return authorized RBAC roles for a document source name."""
    if explicit_roles is not None:
        normalized = sorted(
            {
                str(r).strip().lower()
                for r in explicit_roles
                if str(r).strip()
            }
            | {"admin"}
        )
        return tuple(normalized)

    basename = source_name.replace("\\", "/").split("/")[-1].casefold()
    for prefix, roles in _PREFIX_ROLE_MAP:
        if basename.startswith(prefix):
            return roles

    return ("admin", "analyst")


def format_allowed_roles_metadata(roles: Iterable[str]) -> str:
    """Serialize roles as a Chroma-compatible primitive string."""
    cleaned = sorted({str(r).strip().lower() for r in roles if str(r).strip()} | {"admin"})
    return ",".join(cleaned)


def parse_allowed_roles_metadata(raw: object) -> set[str]:
    """Parse serialized allowed_roles metadata into a lowercase role set."""
    if raw is None:
        return set()
    return {part.strip().lower() for part in str(raw).split(",") if part.strip()}


def is_document_authorized(document: Document, user_role: str | None) -> bool:
    """Return True if user_role is permitted to access this document chunk."""
    if not user_role:
        return True

    role = user_role.strip().lower()
    if role == "admin":
        return True

    metadata = document.metadata or {}
    raw_acl = metadata.get("allowed_roles")
    if raw_acl is not None and str(raw_acl).strip():
        allowed = parse_allowed_roles_metadata(raw_acl)
        return role in allowed

    source = str(metadata.get("source", "")).strip()
    if source:
        return role in set(roles_for_document(source))

    return False


def filter_authorized_documents(
    documents: list[Document],
    user_role: str | None,
) -> list[Document]:
    """Filter retrieved chunks to those authorized for user_role."""
    if not user_role or user_role.strip().lower() == "admin":
        return list(documents)
    return [doc for doc in documents if is_document_authorized(doc, user_role)]
