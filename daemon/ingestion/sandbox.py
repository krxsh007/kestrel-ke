"""Path confinement sandbox and privacy tier classification for ingestion."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal


class SecurityError(PermissionError):
    """Raised when a path escapes configured sandbox boundaries or is invalid."""


class PathSandbox:
    """Enforces that file access stays within configured watched directories."""

    def __init__(
        self,
        watched_dirs: Sequence[Path | str],
        private_dirs: Sequence[Path | str] = (),
        confidential_dirs: Sequence[Path | str] = (),
    ) -> None:
        self.watched_dirs: tuple[Path, ...] = tuple(
            Path(p).expanduser().resolve() for p in watched_dirs
        )
        self.private_dirs: tuple[Path, ...] = tuple(
            Path(p).expanduser().resolve() for p in private_dirs
        )
        self.confidential_dirs: tuple[Path, ...] = tuple(
            Path(p).expanduser().resolve() for p in confidential_dirs
        )

    def _resolve_safely(self, candidate: Path) -> Path:
        abs_path = candidate if candidate.is_absolute() else Path.cwd() / candidate

        # Walk parent prefixes to resolve the deepest existing entry (including
        # dangling symlinks) before re-appending missing trailing components.
        existing = abs_path
        missing_parts: list[str] = []
        while not existing.exists() and not existing.is_symlink():
            parent = existing.parent
            if parent == existing:
                break
            missing_parts.append(existing.name)
            existing = parent

        resolved_prefix = existing.resolve(strict=False)
        if missing_parts:
            return resolved_prefix.joinpath(*reversed(missing_parts)).resolve(strict=False)
        return abs_path.resolve(strict=False)

    def validate_path(self, candidate: Path | str, *, must_exist: bool = False) -> Path:
        """Validate that candidate resolves inside one of the watched directories."""
        raw = str(candidate)
        if not raw or "\x00" in raw:
            raise SecurityError("Invalid path: empty string or null byte detected")

        if not self.watched_dirs:
            raise SecurityError("No watched directories configured")

        expanded = Path(raw).expanduser()
        try:
            resolved = self._resolve_safely(expanded)
        except (OSError, RuntimeError) as exc:
            raise SecurityError(f"Unable to safely resolve path: {candidate!r}") from exc

        if not any(resolved.is_relative_to(root) for root in self.watched_dirs):
            raise SecurityError(f"Path is outside allowed watched directories: {resolved}")

        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"Path does not exist: {resolved}")

        return resolved

    def is_allowed(self, candidate: Path | str) -> bool:
        """Return True if candidate resolves inside the configured sandbox."""
        try:
            self.validate_path(candidate)
        except SecurityError:
            return False
        return True

    def classify_privacy(
        self, candidate: Path | str
    ) -> Literal["standard", "confidential", "local_only"]:
        """Classify a sandboxed path into its privacy tier."""
        resolved = self.validate_path(candidate)
        if any(resolved.is_relative_to(root) for root in self.private_dirs):
            return "local_only"
        if any(resolved.is_relative_to(root) for root in self.confidential_dirs):
            return "confidential"
        return "standard"
