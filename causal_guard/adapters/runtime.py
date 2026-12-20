"""Thin runtime-event adapter shared by MAS framework integrations.

Framework-specific callbacks (LangGraph/LangChain callbacks, AutoGen message
hooks, CrewAI task/step hooks, MetaGPT message observers) only need to call
these methods; normalization into ``RuntimeEvent`` and MAPG construction are
handled uniformly by Stage I.
"""

from __future__ import annotations

from typing import Any

from causal_guard.logger import RuntimeLogger
from causal_guard.schema import RuntimeEvent


class FrameworkAdapter:
    """Record observable framework events through a RuntimeLogger."""

    def __init__(self, logger: RuntimeLogger) -> None:
        self.logger = logger

    def record(
        self,
        event_type: str,
        *,
        content: str = "",
        round_id: int | None = None,
        agent_id: str | None = None,
        source: str | None = None,
        target: str | None = None,
        tool_name: str | None = None,
        tool_args: dict[str, Any] | None = None,
        timestamp: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RuntimeEvent:
        return self.logger.log(
            event_type,
            round_id=round_id,
            agent_id=agent_id,
            source=source,
            target=target,
            content=content,
            tool_name=tool_name,
            tool_args=tool_args,
            timestamp=timestamp,
            metadata=metadata,
        )

    def on_agent_state(self, agent_id: str, content: str, **kwargs: Any) -> RuntimeEvent:
        return self.record("agent_state", agent_id=agent_id, content=content, **kwargs)

    def on_message(self, source: str, target: str, content: str, **kwargs: Any) -> RuntimeEvent:
        return self.record("message", source=source, target=target, content=content, **kwargs)

    def on_external_chunk(self, target: str, content: str, **kwargs: Any) -> RuntimeEvent:
        return self.record("external_chunk", target=target, content=content, **kwargs)

    def on_memory(self, target: str, content: str, **kwargs: Any) -> RuntimeEvent:
        return self.record("memory", target=target, content=content, **kwargs)

    def on_tool_call(self, agent_id: str, tool_name: str, tool_args: dict[str, Any], **kwargs: Any) -> RuntimeEvent:
        return self.record(
            "tool_call",
            agent_id=agent_id,
            tool_name=tool_name,
            tool_args=tool_args,
            content=tool_name,
            **kwargs,
        )

    def on_tool_observation(self, target: str, tool_name: str, content: str, **kwargs: Any) -> RuntimeEvent:
        return self.record(
            "tool_observation",
            target=target,
            tool_name=tool_name,
            content=content,
            **kwargs,
        )
