"""One bounded physical bypass inside an already selected straight corridor."""

import math
from dataclasses import dataclass

from .corridors import project


@dataclass(frozen=True)
class PedestrianPlan:
    waypoints: tuple
    distance_cm: float
    reached_target: bool
    blocked: bool = False
    bypass: bool = False


def plan_pedestrian_bypass(start, waypoints, pedestrians, corridor, clear, cap_cm=4000):
    """Keep clear paths unchanged. No corridor changes or junction crossings.

    The clearance envelope includes both pawn bodies. A bypass is allowed only
    on a single selected segment, with at most 150cm lateral displacement.
    Feature approaches/rejoins have no corridor authorization and cannot detour.
    """
    points = (tuple(start),) + tuple(waypoints)
    distance = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    radius = 110.0
    obstructed = any(math.dist(p, project(p, a, b)) < radius
                     for p in pedestrians for a, b in zip(points, points[1:]))
    if not obstructed:
        if distance > cap_cm - 100:
            # Reserve one metre for measured physical controller drift only
            # throughout the near-cap interval; preserve endpoints at 39m or less.
            remaining, bounded = max(0, cap_cm - 100), []
            for a, b in zip(points, points[1:]):
                length = math.dist(a, b)
                if length > remaining:
                    bounded.append(tuple(a[i] + (b[i] - a[i]) * remaining / length for i in (0, 1)))
                    break
                bounded.append(b)
                remaining -= length
            return PedestrianPlan(tuple(bounded), max(0, cap_cm - 100), False)
        return PedestrianPlan(tuple(waypoints), distance, True)
    if corridor is None or len(waypoints) != 1:
        return PedestrianPlan((), 0, False, True)
    end = waypoints[-1]
    length = math.dist(start, end)
    if length < 1:
        return PedestrianPlan((), 0, False, True)
    unit = tuple((end[i] - start[i]) / length for i in (0, 1))
    normal = (-unit[1], unit[0])
    # Right side relative to travel is deterministic for either heading.
    # Try the other side only when physical clearance rules out the first.
    def legal(point):
        a, b = corridor.start, corridor.end
        dx, dy = b[0] - a[0], b[1] - a[1]
        t = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / (dx * dx + dy * dy)
        return 0 <= t <= 1 and math.dist(point, project(point, a, b)) <= corridor.half_width_cm - 45

    for side in (-1, 1):
        offset = tuple(normal[i] * side * 150 for i in (0, 1))
        # Shift sideways before advancing, then return at the selected endpoint.
        proposed = (tuple(start[i] + offset[i] for i in (0, 1)),
                    tuple(end[i] + offset[i] for i in (0, 1)), tuple(end))
        if not all(legal(p) for p in (start,) + proposed):
            continue
        # Budget includes the lateral steps and 100cm controller reserve. If
        # needed, end early on the same segment rather than crossing a junction.
        remaining = max(0, cap_cm - 400)
        progress = min(length, remaining)
        if progress < 200:
            continue
        destination = tuple(start[i] + unit[i] * progress for i in (0, 1))
        proposed = (proposed[0], tuple(destination[i] + offset[i] for i in (0, 1)), destination)
        path = (tuple(start),) + proposed
        def pawn_clear(a, b, p):
            nearest = project(p, a, b)
            # Pawns already touching can separate laterally. Never approach
            # closer than the initial separation or pass through an overlap.
            separating = (a == tuple(start) and nearest == a and math.dist(a, p) >= 60
                          and math.dist(b, p) >= radius)
            return math.dist(p, nearest) >= radius or separating

        if any(not clear(a, b) or any(not pawn_clear(a, b, p) for p in pedestrians)
               for a, b in zip(path, path[1:])):
            continue
        return PedestrianPlan(proposed, sum(math.dist(a, b) for a, b in zip(path, path[1:])),
                              progress == length, bypass=True)
    return PedestrianPlan((), 0, False, True)
