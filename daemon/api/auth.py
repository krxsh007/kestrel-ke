"""Loopback bearer-token authentication helpers for the Kestrel daemon."""

from __future__ import annotations

import contextlib
import hmac
import os
import secrets
from pathlib import Path


def load_or_create_token(token_path: Path) -> str:
    """Load the daemon API token, generating a 256-bit token when absent.

    The token file is always kept private to the current user (mode ``0600``).
    """
    token_path = Path(token_path)
    token_path.parent.mkdir(parents=True, exist_ok=True)

    if token_path.exists():
        token = token_path.read_text(encoding="utf-8").strip()
        if token:
            os.chmod(token_path, 0o600)
            return token

    token = secrets.token_hex(32)
    fd = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"{token}\n")
    except Exception:
        # ``fdopen`` owns the descriptor once it succeeds; if it failed, close it.
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    os.chmod(token_path, 0o600)
    return token


def verify_token(expected: str, provided: str | None) -> bool:
    """Verify a provided bearer token in constant time."""
    if provided is None:
        return False
    return hmac.compare_digest(expected, provided)


def extract_bearer_token(authorization: str | None) -> str | None:
    """Extract the token from an ``Authorization: Bearer <token>`` header."""
    if not authorization:
        return None
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1]
    return token or None
