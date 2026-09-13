"""Exploration-only extensions without changing the archived turn schema."""

import json
import math
from typing import Any

from pydantic import Field, ValidationError

from benchmark.venue_meetup._core.action_space import VenueAgentTurn

LOCAL_MOVE = 6
NAVIGATE = 7
ACTION_NAMES = ('WAIT', 'STEP_FORWARD', 'LOOK', 'INSPECT', 'COMMUNICATE', 'TRAVEL_TOWARD_NOTE', 'MOVE_LOCAL', 'NAVIGATE')


def normalize_action(payload):
    """Canonical name/number pair, preserving invalidity across transports."""
    error = payload.get('action_error')
    numeric = payload.get('choice', 0)
    named = payload.get('action')
    if 'choice' in payload and (isinstance(numeric, bool) or not isinstance(numeric, int) or numeric not in range(len(ACTION_NAMES))):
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
    target_location_id: str | None = Field(default=None, description='NAVIGATE: location_id from memory.known_destinations. TRAVEL_TOWARD_NOTE: your notebook location_id.')
    memory_updates: list[dict[str, Any]] = Field(default_factory=list)

    def __init__(self, **data):
        choice, action, error = normalize_action(data)
        super().__init__(**{**data, 'choice': choice, 'action': action, 'action_error': error})
        if any(value is not None and not math.isfinite(value)
               for value in (self.angle, self.duration, self.direction)):
            raise ValueError('Action numeric fields must be finite.')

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
        updates = payload.get("memory_updates")
        updates = [item for item in updates[:8] if isinstance(item, dict)] if isinstance(updates, list) else []
        try:
            # The legacy parser stringifies target fields; structured containers
            # are malformed scalar inputs, not meaningful target identifiers.
            scalar_keys = ('angle', 'duration', 'direction', 'clockwise', 'reasoning',
                           'target_affordance_id', 'target_location_id', 'target_venue_id',
                           'target_interactable_id', 'target_description')
            if any(isinstance(payload.get(key), (dict, list)) for key in scalar_keys):
                raise ValueError('Malformed scalar action field.')
            base = VenueAgentTurn.from_json(payload).compact()
            return cls(**base, action=named, action_error=error,
                       target_affordance_id=str(payload.get("target_affordance_id") or "")[:96] or None,
                       target_location_id=str(payload.get("target_location_id") or "")[:96] or None,
                       memory_updates=updates)
        except (ValidationError, ValueError, TypeError, OverflowError):
            # Valid JSON with invalid action fields is an agent mistake, not a
            # provider outage. Never echo the rejected value into public history.
            return cls(choice=-1, action_error='Invalid action fields.', memory_updates=updates)

    @classmethod
    def to_json_schema(cls):
        schema = cls.model_json_schema() if hasattr(cls, "model_json_schema") else cls.schema()
        schema['properties'].pop('action_error', None)
        schema['properties']['action'] = {'type': 'string', 'enum': list(ACTION_NAMES)}
        schema['properties']['choice'].pop('default', None)
        schema['properties']['choice']['description'] = 'Optional numeric equivalent (0..7); omit when using action. NAVIGATE=7 uses a known destination target_location_id.'
        return {"name": "ExplorationTurn", "strict": False, "schema": schema}
