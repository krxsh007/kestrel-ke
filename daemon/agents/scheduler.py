"""Resource-gated idle scheduler for proactive Phase 5 gardener workflows."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

import psutil

from daemon.agents.workflows import GardenerWorkflows
from daemon.config import EngineConfig

logger = logging.getLogger(__name__)


class IdleGardenerScheduler:
    """Runs proactive gardener workflows when the daemon is idle and within budget.

    Checks ``config.gardener.enabled``, elapsed idle time, active interactive
    queries (via ``query_active_event``), and process/system CPU & RAM budgets.
    Immediately yields before the next workflow step whenever an interactive
    query arrives or resource limits are exceeded.
    """

    def __init__(
        self,
        workflows: GardenerWorkflows,
        config: EngineConfig,
        *,
        query_active_event: asyncio.Event | None = None,
        last_activity_fn: Callable[[], float] | None = None,
        poll_interval_s: float = 30.0,
        max_cpu_pct: float = 80.0,
        max_ram_mb: float = 1200.0,
    ) -> None:
        self.workflows = workflows
        self.config = config
        self.query_active_event = query_active_event
        self._default_last_activity = time.monotonic()
        self._last_activity_fn: Callable[[], float] = (
            last_activity_fn
            if last_activity_fn is not None
            else lambda: self._default_last_activity
        )
        self.poll_interval_s = poll_interval_s
        self.max_cpu_pct = max_cpu_pct
        self.max_ram_mb = max_ram_mb

        self._process = psutil.Process()
        self._task: asyncio.Task[None] | None = None
        self._running = False

    def is_system_within_budget(self) -> bool:
        """Return True iff process RSS RAM and system CPU stay within configured limits."""
        rss_mb = float(self._process.memory_info().rss) / (1024.0 * 1024.0)
        cpu_pct = float(psutil.cpu_percent(interval=None))
        return rss_mb <= self.max_ram_mb and cpu_pct <= self.max_cpu_pct

    def is_idle(self) -> bool:
        """Return True iff gardener is enabled, idle threshold elapsed, and no query active."""
        if not self.config.gardener.enabled:
            return False
        if self.query_active_event is not None and self.query_active_event.is_set():
            return False
        elapsed_s = time.monotonic() - self._last_activity_fn()
        return elapsed_s >= self.config.gardener.idle_minutes * 60.0

    async def run_cycle_if_idle(self) -> dict[str, list[dict[str, Any]]] | None:
        """Run gardener workflows sequentially if idle and within resource budgets."""
        if not self.is_idle() or not self.is_system_within_budget():
            return None

        results: dict[str, list[dict[str, Any]]] = {}
        steps: list[tuple[str, Callable[[], Awaitable[list[dict[str, Any]]]]]] = [
            ("link_suggester", self.workflows.run_link_suggester),
            ("contradiction", self.workflows.run_contradiction_detector),
            ("stale_task", self.workflows.run_stale_task_auditor),
        ]

        for name, step_fn in steps:
            if self.query_active_event is not None and self.query_active_event.is_set():
                logger.info("Interactive query active; yielding gardener cycle before %s", name)
                return results
            if not self.is_system_within_budget():
                logger.info(
                    "System resource budget exceeded; yielding gardener cycle before %s",
                    name,
                )
                return results
            results[name] = await step_fn()

        return results

    def start(self) -> None:
        """Start the background polling asyncio task if not already running."""
        if self._task is not None and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="kestrel-idle-gardener")

    async def stop(self) -> None:
        """Cancel and await the background polling asyncio task cleanly."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _loop(self) -> None:
        """Poll at ``poll_interval_s`` and run gardener cycles when idle."""
        while self._running:
            await asyncio.sleep(self.poll_interval_s)
            try:
                await self.run_cycle_if_idle()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Idle gardener cycle failed")
