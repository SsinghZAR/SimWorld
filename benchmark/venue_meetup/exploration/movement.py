"""Bounded, local corridor following. No shortest-path or hidden-target resolver."""

import hashlib
import math
from dataclasses import dataclass

from benchmark.venue_meetup.navigation import segment_clear


def handle(prefix, value):
    return prefix + hashlib.sha256(str(value).encode()).hexdigest()[:12]


def relative_angle(position, yaw, target):
    bearing = math.degrees(math.atan2(target[1] - position[1], target[0] - position[0]))
    return (bearing - yaw + 180) % 360 - 180


def project(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length2 = dx * dx + dy * dy
    t = max(0, min(1, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length2)) if length2 else 0
    return (start[0] + t * dx, start[1] + t * dy)


@dataclass(frozen=True)
class LocalMove:
    affordance_id: str
    waypoints: tuple
    kind: str
    distance_cm: float

    def public(self, position, yaw):
        return {"affordance_id": self.affordance_id, "kind": self.kind,
                "relative_angle_deg": round(relative_angle(position, yaw, self.waypoints[-1])),
                "distance_m": round(self.distance_cm / 100, 1), "duration_ticks": 1}


def bounded_endpoint(start, end, cap):
    length = math.dist(start, end)
    fraction = min(1, cap / length) if length else 0
    return tuple(a + (b - a) * fraction for a, b in zip(start, end))


class LocalNavigator:
    """Graph segments constrain the controller, but only local geometry is exposed."""

    def __init__(self, env):
        self.env = env
        self.offered = {agent: {} for agent in env.agent_ids}
        self.offered_at = {}

    def options(self, agent, position, yaw, approach_targets=()):
        cap = self.env.timing.travel_metres_per_tick * 100
        # Do not offer a destination the controller already considers reached.
        arrival_tolerance = max(self.env.walk_waypoint_radius,
                                self.env.speed * self.env.min_step_duration * .5) + 25
        candidates = []
        layout = self.env.scenario.layout
        for edge in layout.walk_edges:
            # Include physically visible disabled passages too: graph enabled-state
            # must not be a secret blockage oracle. The live controller stops on collision.
            polyline = layout.edge_polyline(edge)
            for start, end in zip(polyline, polyline[1:]):
                anchor = project(position, start, end)
                lateral = math.dist(position, anchor)
                if lateral > 450:
                    continue
                for endpoint in (start, end):
                    if math.dist(anchor, endpoint) <= arrival_tolerance:
                        continue
                    target = bounded_endpoint(anchor, endpoint, max(0, cap - lateral))
                    if abs(relative_angle(position, yaw, target)) > 65:
                        continue
                    if not self.clear(position, anchor) or not self.clear(anchor, target):
                        continue
                    ident = handle("path_", (tuple(round(x) for x in anchor), endpoint))
                    points = (anchor, target) if lateral > 40 else (target,)
                    candidates.append(LocalMove(ident, points, edge.route_kind, lateral + math.dist(anchor, target)))
        for feature_id, target, label in approach_targets:
            distance = math.dist(position, target)
            if arrival_tolerance < distance <= cap and abs(relative_angle(position, yaw, target)) <= 65 and self.clear(position, target):
                candidates.append(LocalMove(handle("approach_", feature_id), (target,), label, distance))
        # Deduplicate coincident edge directions at midpoints, not unknown routes.
        unique = {}
        for move in candidates:
            key = (tuple(round(x / 100) for x in move.waypoints[-1]), move.kind)
            unique[key] = move
        moves = sorted(unique.values(), key=lambda item: (relative_angle(position, yaw, item.waypoints[-1]), item.affordance_id))
        self.offered[agent] = {move.affordance_id: move for move in moves}
        self.offered_at[agent] = tuple(position)
        return [move.public(position, yaw) for move in moves]

    def clear(self, start, end):
        return math.dist(start, end) < 1 or segment_clear(start, end, self.env._obstacles or [])

    def resolve(self, agent, ident):
        position = self.env._actor_xy(self.env.get_agent_state(agent).actor_name)
        if math.dist(position, self.offered_at.get(agent, position)) > 100:
            return None
        return self.offered[agent].get(ident)

    def execute(self, agent, move):
        moved = 0.0
        reached = True
        for point in move.waypoints:
            distance, reached = self.env._walk_segment(agent, point, last_venue=None)
            moved += distance
            if not reached:
                break
        # Manual/local travel must not leave a usable global-routing origin.
        self.env._agent_walk_nodes[agent] = None
        return {"result": "LOCAL_MOVE_OK" if reached else "LOCAL_MOVE_BLOCKED",
                "arrived": reached, "affordance_id": move.affordance_id,
                "planned_distance_cm": move.distance_cm, "moved_cm": moved,
                "mode": "walk", "reason": None if reached else "Movement stopped before the local target."}
