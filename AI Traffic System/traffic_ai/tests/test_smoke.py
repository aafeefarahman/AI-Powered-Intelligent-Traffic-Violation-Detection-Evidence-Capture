"""Phase 0 smoke tests: package imports, DB creation, and fail-closed reviewer gate."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_package_imports_and_db_init():
    import app
    import app.Home
    import core
    import core.auth
    import core.config
    import db
    import db.init_db

    assert app is not None
    assert core is not None
    assert db is not None

    db.init_db.init_database()
    db_path = PROJECT_ROOT / "data" / "traffic_ai.db"
    assert db_path.exists()

    conn = sqlite3.connect(str(db_path))
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    conn.close()
    assert {"cameras", "vehicles", "violations", "evidence", "verification"}.issubset(tables)


def test_reviewer_gate_fails_closed_when_unset(monkeypatch):
    import core.auth as auth

    monkeypatch.delenv("REVIEWER_PASSWORD", raising=False)
    monkeypatch.setattr(auth, "get_reviewer_password", lambda: "")

    assert auth.is_reviewer_gate_configured() is False
    assert auth.verify_reviewer_password("") is False
    assert auth.verify_reviewer_password("changeme-reviewer-pass") is False
    assert auth.verify_reviewer_password(None) is False


def test_reviewer_gate_accepts_only_exact_password(monkeypatch):
    import core.auth as auth

    monkeypatch.setattr(auth, "get_reviewer_password", lambda: "secret-123")
    assert auth.is_reviewer_gate_configured() is True
    assert auth.verify_reviewer_password("wrong") is False
    assert auth.verify_reviewer_password("secret-123") is True
