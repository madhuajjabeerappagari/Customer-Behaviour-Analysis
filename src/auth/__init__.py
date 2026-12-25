"""Authentication, Argon2id password hashing, RBAC, and audit logging package."""

from src.auth.auth_service import (
    ALL_ROLES,
    ROLE_PERMISSIONS,
    AuthService,
    bootstrap_admin_from_env_or_secrets,
    get_allowed_pages,
    has_permission,
    require_permission,
)
from src.auth.security import (
    hash_password,
    needs_rehash,
    sanitize_audit_details,
    validate_password_strength,
    verify_password,
)

__all__ = [
    "ALL_ROLES",
    "AuthService",
    "ROLE_PERMISSIONS",
    "bootstrap_admin_from_env_or_secrets",
    "get_allowed_pages",
    "has_permission",
    "hash_password",
    "needs_rehash",
    "require_permission",
    "sanitize_audit_details",
    "validate_password_strength",
    "verify_password",
]
