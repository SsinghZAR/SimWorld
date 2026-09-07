"""Local street geometry for opening perception, never destination path planning."""

import math
from dataclasses import dataclass

VIEW_HALF_ANGLE = 65.0
CORRIDOR_BAND_CM = 450.0
RECOVERY_RANGE_CM = 2000.0
JUNCTION_RANGE_CM = 900.0
BRANCH_ENTRY_CM = 500.0


def project(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length2 = dx * dx + dy * dy
    t = max(0, min(1, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length2)) if length2 else 0
    return start[0] + t * dx, start[1] + t * dy


def relative_angle(position, yaw, target):
    bearing = math.degrees(math.atan2(target[1] - position[1], target[0] - position[0]))
    return (bearing - yaw + 180) % 360 - 180


def direction_word(angle):
    if abs(angle) <= 25:
        return "ahead"
    if abs(angle) >= 155:
        return "behind"
    return "left" if angle > 0 else "right"


def simplify_straight(points):
    """Remove only redundant waypoints inside an edge, not junction graph nodes."""
    result = []
    for point in points:
        point = tuple(point)
        if result and math.dist(result[-1], point) < 1:
            continue
        while len(result) >= 2:
            a, b = result[-2:]
            ab, bc = (b[0] - a[0], b[1] - a[1]), (point[0] - b[0], point[1] - b[1])
            if abs(ab[0] * bc[1] - ab[1] * bc[0]) > 1e-4 or sum(x * y for x, y in zip(ab, bc)) <= 0:
                break
            result.pop()
        result.append(point)
    return tuple(result)


@dataclass(frozen=True)
class CorridorSegment:
    start: tuple[float, float]
    end: tuple[float, float]
    kind: str
    half_width_cm: float


class CorridorGeometry:
    def __init__(self, layout):
        self.layout = layout
        self.segments = []
        endpoint_directions = {}
        for edge in layout.walk_edges:
            # enabled is intentionally not a sensor: visible physical blockages
            # are handled by geometry and the controller, not hidden graph flags.
            points = simplify_straight(layout.edge_polyline(edge))
            for start, end in zip(points, points[1:]):
                length = math.dist(start, end)
                if length < 1:
                    continue
                direction = ((end[0] - start[0]) / length, (end[1] - start[1]) / length)
                width = 150.0  # Narrow walkway unless an authored street matches.
                midpoint = tuple((a + b) / 2 for a, b in zip(start, end))
                for street in layout.streets:
                    if math.dist(midpoint, project(midpoint, street.start, street.end)) > 50:
                        continue
                    street_length = math.dist(street.start, street.end)
                    if street_length < 1:
                        continue
                    parallel = abs(sum(direction[i] * (street.end[i] - street.start[i]) / street_length for i in (0, 1)))
                    if parallel > .99:
                        width = max(width, min(street.width_cm / 2, 1000))
                self.segments.append(CorridorSegment(start, end, edge.route_kind, width))
                for origin, target in ((start, end), (end, start)):
                    heading = round(math.degrees(math.atan2(target[1] - origin[1], target[0] - origin[0]))) % 360
                    endpoint_directions.setdefault(origin, set()).add(heading)
        self.junctions = set()
        for point, directions in endpoint_directions.items():
            headings = sorted(directions)
            is_bend = len(headings) == 2 and abs((headings[0] - headings[1] + 180) % 360 - 180) < 165
            if len(headings) >= 3 or is_bend:
                self.junctions.add(point)

    def opening_witness(self, segment, junction, endpoint, position, yaw, clear):
        """A visible portion of a nearby mouth can reveal its sideways direction.

        This is an explicit geometric perception aid, not a pixel recognizer or
        a 360-degree map. Behind-camera, occluded and distant openings stay hidden.
        """
        if junction not in self.junctions or math.dist(position, junction) > JUNCTION_RANGE_CM:
            return None
        length = math.dist(junction, endpoint)
        if length < 1:
            return None
        direction = tuple((endpoint[i] - junction[i]) / length for i in (0, 1))
        depth = min(300.0, length / 2)
        centre = tuple(junction[i] + direction[i] * depth for i in (0, 1))
        for offset in (0, -segment.half_width_cm * .8, segment.half_width_cm * .8):
            witness = (centre[0] - direction[1] * offset, centre[1] + direction[0] * offset)
            if (abs(relative_angle(position, yaw, witness)) <= VIEW_HALF_ANGLE
                    and clear(position, witness) and clear(witness, centre)):
                return witness
        return None
