"""Online split-conformal uncertainty calibrator for hybrid local/cloud routing."""

from __future__ import annotations

import logging
import math
import sqlite3
import uuid
from datetime import UTC, datetime

from daemon.storage.db import DatabaseManager

logger = logging.getLogger(__name__)

_GRID_POINTS = 16


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class ConformalCalibrator:
    """Adapts the local/cloud uncertainty threshold using online split-conformal risk control.

    Maintains a rolling window of ``(uncertainty_score, nonconformity_score)`` observations
    for local SLM generations in the ``conformal_calibration`` SQLite table. When the
    empirical finite-sample ``(1 - alpha) * (1 + 1 / m)`` quantile of nonconformity exceeds
    ``max_nonconformity``, the escalation threshold tightens toward ``min_threshold`` to
    route more queries to the stronger cloud model; when local accuracy stays high across
    all uncertainty bins, the threshold relaxes upward toward ``max_threshold``.
    """

    def __init__(
        self,
        db: DatabaseManager,
        *,
        target_miscoverage_alpha: float = 0.15,
        max_nonconformity: float = 0.35,
        min_samples: int = 8,
        window_size: int = 200,
        min_threshold: float = 0.15,
        max_threshold: float = 0.90,
    ) -> None:
        self.db = db
        self.target_miscoverage_alpha = _clamp(float(target_miscoverage_alpha), 1e-6, 1.0 - 1e-6)
        self.max_nonconformity = _clamp(float(max_nonconformity), 0.0, 1.0)
        self.min_samples = max(1, int(min_samples))
        self.window_size = max(self.min_samples, int(window_size))
        low = _clamp(float(min_threshold), 0.0, 1.0)
        high = _clamp(float(max_threshold), 0.0, 1.0)
        if low > high:
            low, high = high, low
        self.min_threshold = low
        self.max_threshold = high

    async def record_sample(
        self,
        *,
        uncertainty_score: float,
        nonconformity_score: float,
        route_target: str,
    ) -> None:
        """Persist a single calibration observation in ``conformal_calibration``."""
        sample_id = str(uuid.uuid4())
        created_at = datetime.now(UTC).isoformat()
        clamped_u = _clamp(float(uncertainty_score), 0.0, 1.0)
        clamped_nc = _clamp(float(nonconformity_score), 0.0, 1.0)
        try:
            await self.db.execute_write(
                "INSERT INTO conformal_calibration("
                "sample_id, uncertainty_score, nonconformity_score, route_target, created_at"
                ") VALUES (?, ?, ?, ?, ?)",
                (sample_id, clamped_u, clamped_nc, route_target, created_at),
            )
        except sqlite3.OperationalError as exc:
            logger.debug("Skipping conformal calibration write (table unavailable): %s", exc)

    def _finite_sample_quantile(self, sorted_scores: list[float]) -> float:
        m = len(sorted_scores)
        if m == 0:
            return 0.0
        level = (1.0 - self.target_miscoverage_alpha) * (1.0 + 1.0 / m)
        rank = math.ceil(m * level - 1e-12)
        idx = min(m - 1, max(0, rank - 1))
        return sorted_scores[idx]

    def _build_candidates(
        self,
        observed_u: list[float],
        base_threshold: float,
    ) -> list[float]:
        candidates: set[float] = {
            self.min_threshold,
            self.max_threshold,
            _clamp(base_threshold, self.min_threshold, self.max_threshold),
        }
        span = self.max_threshold - self.min_threshold
        if span > 0.0:
            for i in range(_GRID_POINTS):
                candidates.add(self.min_threshold + span * (i / (_GRID_POINTS - 1)))
        for u in observed_u:
            if self.min_threshold <= u <= self.max_threshold:
                candidates.add(u)
        return sorted(candidates)

    async def get_calibrated_threshold(self, base_threshold: float) -> float:
        """Compute the risk-controlled local/cloud escalation threshold.

        Returns ``base_threshold`` unchanged until at least ``min_samples`` local
        observations exist (or if the ``conformal_calibration`` table is unavailable).
        """
        base = float(base_threshold)
        try:
            rows = await self.db.fetch_all(
                "SELECT uncertainty_score, nonconformity_score "
                "FROM conformal_calibration "
                "WHERE route_target = 'local' "
                "ORDER BY created_at DESC "
                "LIMIT ?",
                (self.window_size,),
            )
        except sqlite3.OperationalError as exc:
            logger.debug("Conformal calibration table unavailable; using base threshold: %s", exc)
            return base

        if len(rows) < self.min_samples:
            return base

        samples = [
            (
                _clamp(float(row["uncertainty_score"]), 0.0, 1.0),
                _clamp(float(row["nonconformity_score"]), 0.0, 1.0),
            )
            for row in rows
        ]
        observed_u = [u for u, _ in samples]
        max_observed_u = max(observed_u)
        min_bin_size = max(4, self.min_samples // 2)

        candidates = self._build_candidates(observed_u, base)
        evaluated_count = 0
        passing_taus: list[float] = []

        for tau in candidates:
            subset_scores = sorted(nc for u, nc in samples if u <= tau)
            if len(subset_scores) < min_bin_size:
                continue
            evaluated_count += 1
            q_hat = self._finite_sample_quantile(subset_scores)
            if q_hat <= self.max_nonconformity:
                passing_taus.append(tau)

        if evaluated_count == 0:
            selected_tau = _clamp(base, self.min_threshold, self.max_threshold)
        elif not passing_taus:
            selected_tau = self.min_threshold
        elif len(passing_taus) == evaluated_count:
            selected_tau = min(self.max_threshold, max(base, max_observed_u))
        else:
            selected_tau = max(passing_taus)

        smoothed = 0.7 * selected_tau + 0.3 * base
        return float(_clamp(smoothed, self.min_threshold, self.max_threshold))
