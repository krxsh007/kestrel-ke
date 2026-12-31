"""In-process async pub/sub event bus for real-time WebSocket notifications."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime
from typing import Any


class EventBus:
    """Broadcasts structured daemon events to connected ``WS /events`` subscribers."""

    def __init__(self, max_queue_size: int = 128) -> None:
        self._max_queue_size = max_queue_size
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue_size)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    async def publish(self, event_type: str, payload: dict[str, Any] | None = None) -> None:
        message: dict[str, Any] = {
            "type": event_type,
            "payload": payload or {},
            "timestamp": datetime.now(UTC).isoformat(),
        }
        for queue in list(self._subscribers):
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(message)
