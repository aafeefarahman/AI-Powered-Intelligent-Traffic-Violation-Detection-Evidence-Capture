"""Fail-closed reviewer authentication helpers for Verification & evidence access."""

from __future__ import annotations

import hmac
from core.config import get_reviewer_password


def is_reviewer_gate_configured() -> bool:
    """Return True only when REVIEWER_PASSWORD is explicitly set and non-empty."""
    return bool(get_reviewer_password())


def verify_reviewer_password(candidate: str | None) -> bool:
    """Verify reviewer password using constant-time comparison. Fails closed if unset."""
    configured = get_reviewer_password()
    if not configured:
        return False
    if not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), configured.encode("utf-8"))
