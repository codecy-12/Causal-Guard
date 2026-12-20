from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from causal_guard.io import write_jsonl
from causal_guard.schema import RuntimeEvent


class RuntimeLogger:
    """Append-only JSONL logger for MAS runtime hooks."""

    def __init__(self, path: str | Path, *, trace_id: str, task_id: str) -> None:
        self.path = Path(path)
        self.trace_id = trace_id
        self.task_id = task_id
        self.events: list[RuntimeEvent] = []

    def log(
        self,
        event_type: str,
        *,
        round_id: int | None = None,
        agent_id: str | None = None,
        source: str | None = None,
        target: str | None = None,
        content: str = "",
        tool_name: str | None = None,
        tool_args: dict[str, Any] | None = None,
        timestamp: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RuntimeEvent:
        event = RuntimeEvent(
            trace_id=self.trace_id,
            task_id=self.task_id,
            event_type=event_type,
            timestamp=time.time() if timestamp is None else timestamp,
            round_id=round_id,
            agent_id=agent_id,
            source=source,
            target=target,
            content=content,
            tool_name=tool_name,
            tool_args=tool_args,
            metadata=metadata or {},
        )
        self.events.append(event)
        return event

    def flush(self) -> None:
        write_jsonl(self.path, (event.to_dict() for event in self.events))

    def __enter__(self) -> "RuntimeLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self.flush()
