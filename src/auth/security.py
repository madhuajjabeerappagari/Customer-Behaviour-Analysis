"""Cryptographic password hashing (Argon2id), validation & log sanitization.

Security guarantees:
- Uses Argon2id via argon2-cffi with unique random salts per password.
- Constant-time verification via PasswordHasher.verify().
- Enforces password complexity requirements.
- Recursively strips sensitive keys before writing to audit logs.
"""

import re
import secrets
from typing import Any, Dict, List

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

_HASHER = PasswordHasher(
    time_cost=2,
    memory_cost=65536,  # 64 MiB
    parallelism=2,
    hash_len=32,
    salt_len=16,
)

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(password|passwd|pwd|secret|token|api[_-]?key|hash|credential|auth)",
    re.IGNORECASE,
)


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2id with a fresh random salt."""
    if not isinstance(plain_password, str) or not plain_password:
        raise ValueError("Password cannot be empty.")
    return _HASHER.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2id hash safely."""
    if not plain_password or not password_hash:
        return False
    try:
        return bool(_HASHER.verify(password_hash, plain_password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    """Return True if the stored Argon2id hash should be upgraded to current parameters."""
    try:
        return bool(_HASHER.check_needs_rehash(password_hash))
    except InvalidHashError:
        return True


def validate_password_strength(password: str, min_length: int = 8) -> List[str]:
    """Validate password complexity and return list of unmet requirements."""
    errors: List[str] = []
    if not isinstance(password, str):
        return ["Password must be text."]
    if len(password) < min_length:
        errors.append(f"At least {min_length} characters long.")
    if not re.search(r"[A-Z]", password):
        errors.append("At least one uppercase letter (A-Z).")
    if not re.search(r"[a-z]", password):
        errors.append("At least one lowercase letter (a-z).")
    if not re.search(r"\d", password):
        errors.append("At least one number (0-9).")
    if not re.search(r"[^A-Za-z0-9]", password):
        errors.append("At least one special character (e.g. !@#$%^&*).")
    return errors


def generate_session_id() -> str:
    """Return a cryptographically strong opaque session identifier."""
    return secrets.token_urlsafe(24)


def sanitize_audit_details(details: Any) -> Any:
    """Recursively redact sensitive keys so passwords/tokens/secrets are never audited."""
    if isinstance(details, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in details.items():
            if _SENSITIVE_KEY_PATTERN.search(str(k)):
                cleaned[str(k)] = "[REDACTED]"
            else:
                cleaned[str(k)] = sanitize_audit_details(v)
        return cleaned
    if isinstance(details, (list, tuple)):
        return [sanitize_audit_details(item) for item in details]
    return details
