"""Exploration-only extensions without changing the archived turn schema."""

import json
from typing import Any

from pydantic import Field

from benchmark.venue_meetup._core.action_space import VenueAgentTurn

LOCAL_MOVE = 6


class ExplorationTurn(VenueAgentTurn):
    target_affordance_id: str | None = None
    target_location_id: str | None = None
    memory_updates: list[dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def from_json(cls, payload):
        if isinstance(payload, cls):
            return payload
        if isinstance(payload, VenueAgentTurn):
            payload = payload.compact()
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                payload = {}
        if not isinstance(payload, dict):
            payload = {}
        base = VenueAgentTurn.from_json(payload).compact()
        updates = payload.get("memory_updates")
        return cls(**base,
                   target_affordance_id=str(payload.get("target_affordance_id") or "")[:96] or None,
                   target_location_id=str(payload.get("target_location_id") or "")[:96] or None,
                   memory_updates=[item for item in updates[:8] if isinstance(item, dict)]
                   if isinstance(updates, list) else [])

    @classmethod
    def to_json_schema(cls):
        schema = cls.model_json_schema() if hasattr(cls, "model_json_schema") else cls.schema()
        return {"name": "ExplorationTurn", "strict": False, "schema": schema}
