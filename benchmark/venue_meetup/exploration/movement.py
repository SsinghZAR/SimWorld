"""Bounded, local corridor following. No shortest-path or hidden-target resolver."""

import hashlib
import math
from dataclasses import dataclass

from benchmark.venue_meetup.navigation import segment_clear

from .corridors import (
    BRANCH_ENTRY_CM,
    CORRIDOR_BAND_CM,
    JUNCTION_RANGE_CM,
    RECOVERY_RANGE_CM,
    VIEW_HALF_ANGLE,
    CorridorGeometry,
    direction_word,
    project,
    relative_angle,
)
from .pedestrians import plan_pedestrian_bypass


def handle(prefix, value):
    return prefix + hashlib.sha256(str(value).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class LocalMove:
    affordance_id: str
    waypoints: tuple
    kind: str
    distance_cm: float
    observation_basis: str = "visible_corridor"
    stop_at: str = "local_endpoint"
    corridor: object = None  # Internal authorization for a same-segment bypass.

    def public(self, position, yaw):
        angle = round(relative_angle(position, yaw, self.waypoints[-1]))
        return {"affordance_id": self.affordance_id, "kind": self.kind,
                "relative_angle_deg": angle, "direction": direction_word(angle),
                "distance_m": round(self.distance_cm / 100, 1), "duration_ticks": 1,
                "observation_basis": self.observation_basis, "stop_at": self.stop_at}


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
        self.offered_yaw = {}
        self.geometry = None
        self.context = {agent: {} for agent in env.agent_ids}

    def options(self, agent, position, yaw, approach_targets=()):
        cap = self.env.timing.travel_metres_per_tick * 100
        # Do not offer a destination the controller already considers reached.
        arrival_tolerance = max(self.env.walk_waypoint_radius,
                                self.env.speed * self.env.min_step_duration * .5) + 25
        candidates = []
        layout = self.env.scenario.layout
        if self.geometry is None or self.geometry.layout is not layout:
            self.geometry = CorridorGeometry(layout)
        for segment in self.geometry.segments:
            start, end = segment.start, segment.end
            anchor = project(position, start, end)
            lateral = math.dist(position, anchor)
            if lateral > CORRIDOR_BAND_CM:
                if (lateral <= min(RECOVERY_RANGE_CM, cap)
                        and abs(relative_angle(position, yaw, anchor)) <= VIEW_HALF_ANGLE
                        and self.clear(position, anchor)):
                    candidates.append(LocalMove(handle("rejoin_", tuple(round(x) for x in anchor)),
                                                (anchor,), "rejoin visible pavement", lateral,
                                                "visible_nearby_pavement", "pavement"))
                continue
            for endpoint in (start, end):
                if math.dist(anchor, endpoint) <= arrival_tolerance:
                    continue
                target = bounded_endpoint(anchor, endpoint, max(0, cap - lateral))
                basis, stop_at = "visible_corridor", "local_endpoint"
                if abs(relative_angle(position, yaw, target)) > VIEW_HALF_ANGLE:
                    junction = min((start, end), key=lambda point: math.dist(point, anchor))
                    # A nearby mouth, rather than its perpendicular centreline,
                    # is the perceptual evidence for a short branch-entry move.
                    if math.dist(anchor, junction) > CORRIDOR_BAND_CM or junction == endpoint:
                        continue
                    witness = self.geometry.opening_witness(segment, junction, endpoint, position, yaw, self.clear)
                    if witness is None:
                        continue
                    anchor = junction
                    lateral = math.dist(position, anchor)
                    target = bounded_endpoint(anchor, endpoint, min(BRANCH_ENTRY_CM, cap - lateral))
                    basis, stop_at = "visible_street_opening", "branch_entry"
                if not self.clear(position, anchor) or not self.clear(anchor, target):
                    continue
                if math.dist(position, target) <= arrival_tolerance:
                    continue
                ident = handle("path_", (tuple(round(x) for x in anchor), endpoint, basis))
                points = (anchor, target) if lateral > arrival_tolerance else (target,)
                # Controller tolerance must not turn the skipped anchor into a
                # shortcut through a wall.
                if len(points) == 1 and not self.clear(position, target):
                    continue
                candidates.append(LocalMove(ident, points, segment.kind,
                                            lateral + math.dist(anchor, target), basis, stop_at, segment))
        for feature_id, target, label in approach_targets:
            distance = math.dist(position, target)
            if arrival_tolerance < distance <= cap and abs(relative_angle(position, yaw, target)) <= VIEW_HALF_ANGLE and self.clear(position, target):
                candidates.append(LocalMove(handle("approach_", feature_id), (target,), label, distance))
        # Deduplicate coincident edge directions at midpoints, not unknown routes.
        unique = {}
        for move in candidates:
            key = (tuple(round(x / 100) for x in move.waypoints[-1]), move.kind)
            unique[key] = move
        moves = sorted(unique.values(), key=lambda item: (relative_angle(position, yaw, item.waypoints[-1]), item.affordance_id))
        self.offered[agent] = {move.affordance_id: move for move in moves}
        self.offered_at[agent] = tuple(position)
        self.offered_yaw[agent] = yaw
        direction_bins = {round(relative_angle(position, yaw, move.waypoints[-1]) / 30) for move in moves}
        self.context[agent] = {
            "scope": "current-view corridor/opening geometry; not a global map",
            "junction_visible": (len(direction_bins) > 1 or any(move.observation_basis == "visible_street_opening" for move in moves))
            and any(math.dist(position, point) <= JUNCTION_RANGE_CM for point in self.geometry.junctions),
            "local_move_count": len(moves),
        }
        return [move.public(position, yaw) for move in moves]

    def clear(self, start, end):
        geometry = getattr(self.env, '_exploration_geometry', None)
        if geometry is not None:
            if geometry.scenario is not self.env.scenario:
                from .geometry import ExplorationGeometry
                geometry = self.env._exploration_geometry = ExplorationGeometry(self.env.scenario)
            return geometry.clear(start, end)
        return math.dist(start, end) < 1 or segment_clear(start, end, self.env._obstacles or [])

    def resolve(self, agent, ident):
        position = self.env._actor_xy(self.env.get_agent_state(agent).actor_name)
        if math.dist(position, self.offered_at.get(agent, position)) > 100:
            return None
        yaw = self.env.get_kinematic_state(agent)["yaw_deg"]
        if abs((yaw - self.offered_yaw.get(agent, yaw) + 180) % 360 - 180) > 5:
            return None
        return self.offered[agent].get(ident)

    def execute(self, agent, move):
        start = self.env._actor_xy(self.env.get_agent_state(agent).actor_name)
        pedestrians = [self.env._actor_xy(self.env.get_agent_state(other).actor_name)
                       for other in self.env.agent_ids if other != agent]
        cap = self.env.timing.travel_metres_per_tick * 100
        plan = plan_pedestrian_bypass(start, move.waypoints, pedestrians, move.corridor, self.clear, cap)
        moved = 0.0
        reached = not plan.blocked
        settings = {key: getattr(self.env, key) for key in ('walk_waypoint_radius', 'min_step_duration', 'max_step_duration')}
        try:
            if plan.bypass or not plan.reached_target:
                # Existing 250cm arrival tolerance would skip a 150cm sidestep.
                # Keep physical speed unchanged and shorten only local bursts.
                self.env.walk_waypoint_radius = 20.0
                self.env.min_step_duration = min(settings['min_step_duration'], .02)
                self.env.max_step_duration = min(settings['max_step_duration'], .2)
            for point in plan.waypoints:
                current = self.env._actor_xy(self.env.get_agent_state(agent).actor_name)
                if (plan.bypass or not plan.reached_target) and moved + math.dist(current, point) > cap - 25:
                    reached = False
                    break
                if not self.clear(current, point):
                    reached = False
                    break
                distance, reached = self.env._walk_segment(agent, point, last_venue=None)
                moved += distance
                if not reached:
                    break
        finally:
            for key, value in settings.items():
                setattr(self.env, key, value)
        # Manual/local travel must not leave a usable global-routing origin.
        self.env._agent_walk_nodes[agent] = None
        return {"result": "LOCAL_MOVE_OK" if reached else "LOCAL_MOVE_BLOCKED",
                "arrived": reached and plan.reached_target, "reached_local_target": reached and plan.reached_target,
                "affordance_id": move.affordance_id,
                "planned_distance_cm": plan.distance_cm, "moved_cm": moved,
                "endpoint_internal": self.env._actor_xy(self.env.get_agent_state(agent).actor_name),
                "mode": "walk", "reason": None if reached else "Movement stopped before the local target."}
