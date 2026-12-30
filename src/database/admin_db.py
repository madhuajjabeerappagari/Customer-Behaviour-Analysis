"""Safe SQLite migrations & repository for Admin, RBAC, Auth, and Audit tables.

Strictly additive: NEVER modifies, truncates, or deletes existing customer,
transaction, dataset_imports, customer_segments, or model_runs records.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Dict, Iterator, List, Optional

import pandas as pd

from src.config import DB_PATH
from src.logger import get_logger

logger = get_logger("cba.admin_db")

ADMIN_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS roles (
    role_id INTEGER PRIMARY KEY AUTOINCREMENT,
    role_name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    permissions_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role_name TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    must_change_password INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_login_at TEXT,
    FOREIGN KEY (role_name) REFERENCES roles (role_name)
);

CREATE INDEX IF NOT EXISTS idx_users_role ON users(role_name);
CREATE INDEX IF NOT EXISTS idx_users_active ON users(is_active);

CREATE TABLE IF NOT EXISTS audit_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_username TEXT NOT NULL,
    actor_role TEXT,
    action TEXT NOT NULL,
    resource TEXT,
    status TEXT NOT NULL,
    details_json TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_logs(action);

CREATE TABLE IF NOT EXISTS login_history (
    login_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    role_name TEXT,
    success INTEGER NOT NULL,
    failure_reason TEXT,
    session_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_login_username_time ON login_history(username, created_at);

CREATE TABLE IF NOT EXISTS dataset_history (
    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    file_format TEXT,
    row_count INTEGER DEFAULT 0,
    column_count INTEGER DEFAULT 0,
    missing_cells INTEGER DEFAULT 0,
    backup_path TEXT,
    action TEXT NOT NULL,
    uploaded_by TEXT NOT NULL,
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_history (
    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    params_json TEXT,
    triggered_by TEXT NOT NULL,
    artifact_path TEXT,
    status TEXT NOT NULL DEFAULT 'SUCCESS',
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

DEFAULT_ROLES = [
    (
        "ADMIN",
        "Full system administrator with user, role, dataset, model, settings, and audit permissions.",
        [
            "analytics:read",
            "ml:run",
            "ml:retrain",
            "reports:export",
            "bi:query",
            "dataset:upload",
            "dataset:admin",
            "users:manage",
            "settings:manage",
            "audit:read",
            "admin:access",
        ],
    ),
    (
        "ANALYST",
        "Data analyst with access to analytics, ML predictions, recommendations, BI assistant, and reports.",
        [
            "analytics:read",
            "ml:run",
            "reports:export",
            "bi:query",
            "dataset:upload",
        ],
    ),
    (
        "VIEWER",
        "Read-only stakeholder with access to approved analytics dashboards and report downloads.",
        [
            "analytics:read",
            "reports:export",
        ],
    ),
]

DEFAULT_SETTINGS = {
    "session_timeout_minutes": "60",
    "max_failed_login_attempts": "5",
    "lockout_window_minutes": "15",
    "default_currency": "£",
    "backup_before_dataset_replace": "true",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class AdminRepository:
    """Thread-safe additive SQLite repository for auth, RBAC, audit & admin metadata."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_migrations()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            logger.error("Admin SQLite error on %s: %s", self.db_path, exc)
            raise
        finally:
            conn.close()

    def run_migrations(self) -> None:
        """Create missing admin tables & seed default roles/settings idempotently."""
        now = _utc_now()
        with self.connect() as conn:
            conn.executescript(ADMIN_SCHEMA_SQL)
            for role_name, desc, perms in DEFAULT_ROLES:
                conn.execute(
                    """
                    INSERT INTO roles (role_name, description, permissions_json)
                    VALUES (?, ?, ?)
                    ON CONFLICT(role_name) DO UPDATE SET
                        description = excluded.description,
                        permissions_json = excluded.permissions_json
                    """,
                    (role_name, desc, json.dumps(perms)),
                )
            for key, value in DEFAULT_SETTINGS.items():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO system_settings (setting_key, setting_value, updated_by, updated_at)
                    VALUES (?, ?, 'system_init', ?)
                    """,
                    (key, value, now),
                )
        logger.info("Admin DB migrations verified on %s", self.db_path)

    # --- Users & Roles ---
    def get_roles(self) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query("SELECT * FROM roles ORDER BY role_id", conn)

    def get_user_by_username(self, username: str) -> Optional[Dict[str, object]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE LOWER(username) = LOWER(?)",
                (str(username).strip(),),
            ).fetchone()
            return dict(row) if row else None

    def get_user_by_email(self, email: str) -> Optional[Dict[str, object]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE LOWER(email) = LOWER(?)",
                (str(email).strip(),),
            ).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id: int) -> Optional[Dict[str, object]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (int(user_id),)).fetchone()
            return dict(row) if row else None

    def count_users(self, active_only: bool = False, role_name: Optional[str] = None) -> int:
        clauses = []
        params: List[object] = []
        if active_only:
            clauses.append("is_active = 1")
        if role_name:
            clauses.append("role_name = ?")
            params.append(role_name.upper())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as conn:
            row = conn.execute(f"SELECT COUNT(*) FROM users {where_sql}", tuple(params)).fetchone()
            return int(row[0]) if row else 0

    def list_users_safe(
        self,
        search: str = "",
        role_filter: Optional[str] = None,
        active_filter: Optional[bool] = None,
    ) -> pd.DataFrame:
        """List users WITHOUT password_hash column."""
        clauses = []
        params: List[object] = []
        if search and search.strip():
            like = f"%{search.strip()}%"
            clauses.append("(username LIKE ? OR email LIKE ? OR full_name LIKE ?)")
            params.extend([like, like, like])
        if role_filter and role_filter != "ALL":
            clauses.append("role_name = ?")
            params.append(role_filter.upper())
        if active_filter is not None:
            clauses.append("is_active = ?")
            params.append(1 if active_filter else 0)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            "SELECT user_id, username, email, full_name, role_name, is_active, "
            "must_change_password, created_at, updated_at, last_login_at "
            f"FROM users {where_sql} ORDER BY user_id ASC"
        )
        with self.connect() as conn:
            return pd.read_sql_query(query, conn, params=tuple(params))

    def create_user_record(
        self,
        username: str,
        email: str,
        full_name: str,
        password_hash: str,
        role_name: str,
        is_active: bool = True,
        must_change_password: bool = False,
    ) -> int:
        now = _utc_now()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO users
                    (username, email, full_name, password_hash, role_name,
                     is_active, must_change_password, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    username.strip().lower(),
                    email.strip().lower(),
                    full_name.strip(),
                    password_hash,
                    role_name.strip().upper(),
                    1 if is_active else 0,
                    1 if must_change_password else 0,
                    now,
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def update_user_record(
        self,
        user_id: int,
        full_name: Optional[str] = None,
        email: Optional[str] = None,
        role_name: Optional[str] = None,
        is_active: Optional[bool] = None,
        password_hash: Optional[str] = None,
        must_change_password: Optional[bool] = None,
    ) -> None:
        fields = ["updated_at = ?"]
        params: List[object] = [_utc_now()]
        if full_name is not None:
            fields.append("full_name = ?")
            params.append(full_name.strip())
        if email is not None:
            fields.append("email = ?")
            params.append(email.strip().lower())
        if role_name is not None:
            fields.append("role_name = ?")
            params.append(role_name.strip().upper())
        if is_active is not None:
            fields.append("is_active = ?")
            params.append(1 if is_active else 0)
        if password_hash is not None:
            fields.append("password_hash = ?")
            params.append(password_hash)
        if must_change_password is not None:
            fields.append("must_change_password = ?")
            params.append(1 if must_change_password else 0)
        params.append(int(user_id))
        with self.connect() as conn:
            conn.execute(f"UPDATE users SET {', '.join(fields)} WHERE user_id = ?", tuple(params))

    def record_last_login(self, user_id: int) -> None:
        now = _utc_now()
        with self.connect() as conn:
            conn.execute("UPDATE users SET last_login_at = ? WHERE user_id = ?", (now, int(user_id)))

    # --- Login History ---
    def log_login_event(
        self,
        username: str,
        success: bool,
        role_name: str = "",
        failure_reason: str = "",
        session_id: str = "",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO login_history (username, role_name, success, failure_reason, session_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(username).strip().lower(),
                    str(role_name),
                    1 if success else 0,
                    str(failure_reason),
                    str(session_id)[:12] if session_id else "",  # truncate opaque id only
                    _utc_now(),
                ),
            )

    def count_recent_failed_logins(self, username: str, window_minutes: int = 15) -> int:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM login_history
                WHERE LOWER(username) = LOWER(?)
                  AND success = 0
                  AND datetime(created_at) >= datetime('now', ?)
                """,
                (str(username).strip(), f"-{int(window_minutes)} minutes"),
            ).fetchone()
            return int(row[0]) if row else 0

    def get_login_history(self, limit: int = 200) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT login_id, username, role_name, success, failure_reason, created_at "
                "FROM login_history ORDER BY login_id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )

    # --- Audit Logs (sanitized) ---
    def log_audit_event(
        self,
        actor_username: str,
        actor_role: str,
        action: str,
        resource: str = "",
        status: str = "SUCCESS",
        details: Optional[Dict[str, object]] = None,
    ) -> int:
        from src.auth.security import sanitize_audit_details

        safe_details = sanitize_audit_details(details or {})
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO audit_logs
                    (actor_username, actor_role, action, resource, status, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(actor_username),
                    str(actor_role),
                    str(action),
                    str(resource),
                    str(status),
                    json.dumps(safe_details, default=str),
                    _utc_now(),
                ),
            )
            return int(cursor.lastrowid)

    def get_audit_logs(
        self,
        limit: int = 300,
        action_filter: Optional[str] = None,
        actor_filter: Optional[str] = None,
        status_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        clauses = []
        params: List[object] = []
        if action_filter and action_filter != "ALL":
            clauses.append("action = ?")
            params.append(action_filter)
        if actor_filter and actor_filter.strip():
            clauses.append("LOWER(actor_username) LIKE LOWER(?)")
            params.append(f"%{actor_filter.strip()}%")
        if status_filter and status_filter != "ALL":
            clauses.append("status = ?")
            params.append(status_filter)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self.connect() as conn:
            return pd.read_sql_query(
                f"SELECT log_id, actor_username, actor_role, action, resource, status, details_json, created_at "
                f"FROM audit_logs {where_sql} ORDER BY log_id DESC LIMIT ?",
                conn,
                params=tuple(params),
            )

    # --- Dataset History ---
    def log_dataset_event(
        self,
        dataset_name: str,
        file_format: str,
        row_count: int,
        column_count: int,
        missing_cells: int,
        uploaded_by: str,
        action: str = "UPLOAD",
        backup_path: str = "",
        notes: str = "",
    ) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO dataset_history
                    (dataset_name, file_format, row_count, column_count, missing_cells,
                     backup_path, action, uploaded_by, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_name,
                    file_format,
                    int(row_count),
                    int(column_count),
                    int(missing_cells),
                    backup_path,
                    action,
                    uploaded_by,
                    notes,
                    _utc_now(),
                ),
            )
            return int(cursor.lastrowid)

    def get_dataset_history(self, limit: int = 100) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM dataset_history ORDER BY history_id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )

    # --- Model History ---
    def log_model_event(
        self,
        model_name: str,
        algorithm: str,
        metrics: Dict[str, object],
        triggered_by: str,
        params: Optional[Dict[str, object]] = None,
        artifact_path: str = "",
        status: str = "SUCCESS",
        notes: str = "",
    ) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO model_history
                    (model_name, algorithm, metrics_json, params_json, triggered_by,
                     artifact_path, status, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_name,
                    algorithm,
                    json.dumps(metrics, default=str),
                    json.dumps(params or {}, default=str),
                    triggered_by,
                    artifact_path,
                    status,
                    notes,
                    _utc_now(),
                ),
            )
            return int(cursor.lastrowid)

    def get_model_history(self, limit: int = 100) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM model_history ORDER BY history_id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )

    # --- System Settings ---
    def get_settings(self) -> Dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT setting_key, setting_value FROM system_settings").fetchall()
            return {str(r[0]): str(r[1]) for r in rows}

    def update_setting(self, key: str, value: str, updated_by: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO system_settings (setting_key, setting_value, updated_by, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (str(key), str(value), str(updated_by), _utc_now()),
            )
