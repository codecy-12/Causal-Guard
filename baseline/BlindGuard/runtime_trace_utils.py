from __future__ import annotations

from typing import Any


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return str(value)


class RuntimeTraceMixin:
    def _init_runtime_trace(self) -> None:
        self.runtime_trace: list[dict[str, Any]] = []
        self._runtime_next_round_id = 1

    def _role_for_agent(self, agent_idx: int) -> str:
        attackers = {int(idx) for idx in getattr(self, "attacker_idxes", [])}
        return "attacker" if int(agent_idx) in attackers else "normal"

    def _normalise_agent_ids(self, agent_ids: Any) -> list[int]:
        if agent_ids is None:
            return []
        if isinstance(agent_ids, (str, bytes)):
            agent_ids = [agent_ids]
        output = []
        for agent_id in agent_ids:
            text = str(agent_id).replace("agent_", "")
            try:
                output.append(int(text))
            except ValueError:
                continue
        return output

    def _record_llm_call(
        self,
        *,
        round_id: int,
        agent_idx: int,
        prompt: str,
        response: str,
        incoming_agent_ids: Any = None,
        available_incoming_agent_ids: Any = None,
        incoming_views: Any = None,
        source_kind: str = "message",
        stage: str = "reasoning",
        source_payload: Any = None,
    ) -> None:
        if not hasattr(self, "runtime_trace"):
            self._init_runtime_trace()
        agent_idx = int(agent_idx)
        used_incoming_ids = self._normalise_agent_ids(incoming_agent_ids)
        available_incoming_ids = self._normalise_agent_ids(available_incoming_agent_ids)
        event = {
            "event_type": "llm_call",
            "round_id": int(round_id),
            "agent_idx": agent_idx,
            "agent_id": f"agent_{agent_idx}",
            "role": self._role_for_agent(agent_idx),
            "stage": stage,
            "source_kind": source_kind,
            "prompt": str(prompt),
            "response": str(response),
            "incoming_agent_ids": used_incoming_ids,
            "available_incoming_agent_ids": available_incoming_ids,
            "incoming_views": _json_safe(incoming_views),
            "model_type": str(getattr(self, "model_type", "")),
            "system_prompt": str(getattr(self, "system_prompts", [""])[agent_idx]),
        }
        if source_payload is not None:
            event["source_payload"] = _json_safe(source_payload)
        self.runtime_trace.append(event)
