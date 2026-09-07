"""Private observed records and an agent-written, zero-time location notebook."""

from copy import deepcopy

MAX_NOTES = 64


def bounded_text(value, limit):
    return str(value or "").strip()[:limit]


class DiscoveryMemory:
    def __init__(self, agents):
        self.observed = {agent: {} for agent in agents}
        self.notes = {agent: {} for agent in agents}
        self.events = []

    def observe(self, agent, feature, tick):
        """Only call on information included in a delivered sensor observation."""
        ident = feature["feature_id"]
        first = ident not in self.observed[agent]
        record = deepcopy(feature)
        # Current bearings/distances are not live trackers for off-screen places.
        record.pop("distance_m", None)
        record.pop("relative_angle_deg", None)
        record["first_seen_tick"] = self.observed[agent].get(ident, {}).get("first_seen_tick", tick)
        record["last_seen_tick"] = tick
        record["provenance"] = "observed"
        self.observed[agent][ident] = record
        if first:
            self.events.append({"agent": agent, "tick": tick, **deepcopy(record)})

    def remember_location(self, agent, update, *, tick, inbox):
        """No scene/graph lookup. Reported/hypothesised places need not exist."""
        name = bounded_text(update.get("name"), 100)
        if not name:
            return {"status": "rejected", "reason": "A location name is required."}
        ident = bounded_text(update.get("location_id"), 96)
        if not ident:
            existing = next((key for key, note in self.notes[agent].items() if note["name"] == name), None)
            ident = existing or f"note_{len(self.notes[agent]) + 1}"
        if ident not in self.notes[agent] and len(self.notes[agent]) >= MAX_NOTES:
            return {"status": "rejected", "reason": "Notebook full; update an existing location_id."}
        provenance = str(update.get("provenance", "hypothesis"))
        source = bounded_text(update.get("source"), 96)
        # Validate only that the cited observation/message exists, not the claim.
        reference = None
        if provenance == "observed" and source in self.observed[agent]:
            reference = {"feature_id": source}
        elif provenance == "reported":
            message = next((msg for msg in inbox if f"{msg['sender']}:{msg['step']}" == source), None)
            if message:
                reference = {"message_id": source, "content": message["content"]}
        if reference is None:
            provenance = "hypothesis"
        self.notes[agent][ident] = {
            "location_id": ident, "name": name,
            "description": bounded_text(update.get("description"), 1024),
            "provenance": provenance, "source": source,
            "source_record": reference, "claim_verified": False, "updated_tick": tick,
        }
        return {"status": "saved", "location_id": ident, "provenance": provenance}

    def snapshot(self, agent):
        return {"observed_features": deepcopy(list(self.observed[agent].values())),
                "location_notes": deepcopy(list(self.notes[agent].values()))}
