"""Exploration-only extensions without changing the archived turn schema."""

import json
from typing import Any

from pydantic import Field

from benchmark.venue_meetup._core.action_space import VenueAgentTurn

LOCAL_MOVE = 6
ACTION_NAMES = ('WAIT', 'STEP_FORWARD', 'LOOK', 'INSPECT', 'COMMUNICATE', 'TRAVEL_TOWARD_NOTE', 'MOVE_LOCAL')


def normalize_action(payload):
    """Canonical name/number pair, preserving invalidity across transports."""
    error = payload.get('action_error')
    numeric = payload.get('choice', 0)
    named = payload.get('action')
    if 'choice' in payload and (isinstance(numeric, bool) or not isinstance(numeric, int) or numeric not in range(7)):
        error = error or 'Invalid numeric choice.'
    if 'action' in payload:
        if named not in ACTION_NAMES:
            error = error or 'Unknown action name.'
        elif 'choice' in payload and numeric != ACTION_NAMES.index(named):
            error = error or 'Conflicting action name and numeric choice.'
        else:
            numeric = ACTION_NAMES.index(named)
    return (-1, None, error) if error else (numeric, ACTION_NAMES[numeric], None)


class ExplorationTurn(VenueAgentTurn):
    action: str | None = None
    action_error: str | None = Field(default=None, exclude=True)
    target_affordance_id: str | None = None
    target_location_id: str | None = None
    memory_updates: list[dict[str, Any]] = Field(default_factory=list)

    def __init__(self, **data):
        choice, action, error = normalize_action(data)
        super().__init__(**{**data, 'choice': choice, 'action': action, 'action_error': error})

    def compact(self):
        # Base serialization cannot recurse into from_json. Constructors already
        # canonicalize; this also protects callers that mutated a model field.
        payload = super().compact()
        choice, action, _ = normalize_action({**payload, 'action_error': self.action_error})
        return {**payload, 'choice': choice, 'action': action}

    @classmethod
    def from_json(cls, payload):
        if isinstance(payload, cls):
            payload = payload.compact()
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
        numeric, named, error = normalize_action(payload)
        payload['choice'] = numeric
        base = VenueAgentTurn.from_json(payload).compact()
        updates = payload.get("memory_updates")
        return cls(**base, action=named, action_error=error,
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
