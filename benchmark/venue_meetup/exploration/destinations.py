"""Private grounded route references, independent of unverified notebook claims."""

import re
from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class Destination:
    location_id: str
    name: str
    venue_id_internal: str
    provenance: str
    source: str

    def public(self):
        return {'location_id': self.location_id, 'name': self.name,
                'provenance': self.provenance, 'source': self.source}


def mentioned_destinations(content, known):
    """Exact bounded name/ID mentions, using only the sender's grounded set.

    Ambiguous duplicate names do not select a venue. An explicit unique opaque
    ID can still identify it. No scenario lookup or suitability interpretation.
    """
    tokens = {}
    for destination in known:
        for token in (destination.location_id, destination.name):
            tokens.setdefault(token.casefold(), {})[destination.location_id] = destination
    selected = {}
    for token, matches in tokens.items():
        if len(matches) != 1 or not token:
            continue
        if re.search(r'(?<!\w)' + re.escape(token) + r'(?!\w)', content.casefold()):
            destination = next(iter(matches.values()))
            selected[destination.location_id] = destination
    return tuple(selected[key] for key in sorted(selected))


class KnownDestinations:
    def __init__(self, agents):
        self.by_agent = {agent: {} for agent in agents}

    def observe(self, agent, location_id, name, venue_id, feature_id):
        self.by_agent[agent][location_id] = Destination(location_id, name, venue_id, 'observed', feature_id)

    def frozen(self, agent):
        return tuple(self.by_agent[agent].values())

    def resolve(self, agent, location_id):
        return self.by_agent[agent].get(location_id)

    def receive(self, message, sender_knowledge):
        # Use the bus's cleaned/truncated text and actual delivered recipients.
        for destination in mentioned_destinations(message.content, sender_knowledge):
            for recipient in message.delivered_to:
                if recipient not in self.by_agent or recipient == message.sender:
                    continue
                self.by_agent[recipient].setdefault(destination.location_id, Destination(
                    destination.location_id, destination.name, destination.venue_id_internal,
                    'reported', f'{message.sender}:{message.step}'))

    def snapshot(self, agent):
        return [deepcopy(destination.public()) for destination in self.by_agent[agent].values()]
