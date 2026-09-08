"""Exploration-only extensions without changing the archived turn schema."""

import json
from typing import Any

from pydantic import Field

from benchmark.venue_meetup._core.action_space import VenueAgentTurn

LOCAL_MOVE = 6
ACTION_NAMES = ('WAIT', 'STEP_FORWARD', 'LOOK', 'INSPECT', 'COMMUNICATE', 'TRAVEL_TOWARD_NOTE', 'MOVE_LOCAL')


class ExplorationTurn(VenueAgentTurn):
    action: str | None = None
    action_error: str | None = Field(default=None, exclude=True)
    target_affordance_id: str | None = None
    target_location_id: str | None = None
    memory_updates: list[dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def from_json(cls, payload):
        if isinstance(payload, cls):
            if payload.action_error:
                return payload
            fields = payload.model_fields_set if hasattr(payload, 'model_fields_set') else payload.__fields_set__
            data = payload.compact()
            if 'choice' not in fields:
                data.pop('choice', None)
            if payload.action is None:
                data.pop('action', None)
            payload = data
        if isinstance(payload, VenueAgentTurn):
            payload = payload.compact()
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                payload = {}
        if not isinstance(payload, dict):
            payload = {}
        payload = dict(payload)
        error = None
        named = payload.get('action')
        numeric = payload.get('choice', 0)
        if 'choice' in payload and (isinstance(numeric, bool) or not isinstance(numeric, int) or numeric not in range(7)):
            error = 'Invalid numeric choice.'
        if 'action' in payload:
            if named not in ACTION_NAMES:
                error = 'Unknown action name.'
            elif 'choice' in payload and numeric != ACTION_NAMES.index(named):
                error = 'Conflicting action name and numeric choice.'
            else:
                numeric = ACTION_NAMES.index(named)
        payload['choice'] = -1 if error else numeric
        base = VenueAgentTurn.from_json(payload).compact()
        updates = payload.get("memory_updates")
        return cls(**base, action=ACTION_NAMES[numeric] if not error else None, action_error=error,
                   target_affordance_id=str(payload.get("target_affordance_id") or "")[:96] or None,
                   target_location_id=str(payload.get("target_location_id") or "")[:96] or None,
                   memory_updates=[item for item in updates[:8] if isinstance(item, dict)]
                   if isinstance(updates, list) else [])

    @classmethod
    def to_json_schema(cls):
        schema = cls.model_json_schema() if hasattr(cls, "model_json_schema") else cls.schema()
        schema['properties'].pop('action_error', None)
        schema['properties']['action'] = {'type': 'string', 'enum': list(ACTION_NAMES)}
        schema['properties']['choice'].pop('default', None)
        schema['properties']['choice']['description'] = 'Optional archived numeric equivalent (0..6); omit when using action.'
        return {"name": "ExplorationTurn", "strict": False, "schema": schema}
