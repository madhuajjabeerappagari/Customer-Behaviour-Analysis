"""Secure CLI bootstrap utility to create the initial ADMIN account.

Usage (interactive hidden password prompt — never echoes secrets to terminal):
    python -m src.auth.setup_admin
"""

import getpass
import sys

from src.auth.auth_service import bootstrap_admin_from_env_or_secrets
from src.auth.security import hash_password, validate_password_strength
from src.database.admin_db import AdminRepository


def main() -> None:
    repo = AdminRepository()

    created, msg = bootstrap_admin_from_env_or_secrets(repo)
    if created:
        print(f"SUCCESS: {msg}")
        return
    if repo.count_users(active_only=True, role_name="ADMIN") > 0:
        print("An active ADMIN account already exists. Use the Admin Panel to manage users.")
        return

    print("=== Secure Initial ADMIN Account Setup ===")
    print("Password policy: >=8 chars, uppercase, lowercase, number, special character.")
    username = input("Admin username: ").strip().lower()
    email = input("Admin email: ").strip().lower()
    full_name = input("Full name [System Administrator]: ").strip() or "System Administrator"
    password = getpass.getpass("Admin password (hidden): ")
    confirm = getpass.getpass("Confirm password (hidden): ")

    if password != confirm:
        print("ERROR: Passwords do not match.")
        sys.exit(1)

    pw_errors = validate_password_strength(password)
    if pw_errors:
        print("ERROR: Weak password:")
        for e in pw_errors:
            print(f"  - {e}")
        sys.exit(1)

    repo.create_user_record(
        username=username,
        email=email,
        full_name=full_name,
        password_hash=hash_password(password),
        role_name="ADMIN",
        is_active=True,
    )
    repo.log_audit_event(
        actor_username="cli_setup",
        actor_role="SYSTEM",
        action="INITIAL_ADMIN_CREATED",
        resource=f"user:{username}",
        status="SUCCESS",
        details={"source": "cli_getpass"},
    )
    print(f"SUCCESS: Initial ADMIN account '{username}' created securely in SQLite.")


if __name__ == "__main__":
    main()
