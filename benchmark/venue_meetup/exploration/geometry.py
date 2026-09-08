"""Measured solid footprints for local physical movement, never global routing."""

import math
from dataclasses import dataclass

from benchmark.venue_meetup.building_catalog import building_bbox
from benchmark.venue_meetup.district_dressing import plan_shell_footprints

PAWN_CLEARANCE_CM = 50.0


@dataclass(frozen=True)
class SolidBox:
    center: tuple
    half_extents: tuple
    yaw_deg: float = 0.0
    label_internal: str = ''

    def intersects(self, start, end, clearance=PAWN_CLEARANCE_CM):
        """Finite segment against an inflated OBB; touching counts as blocked.

        Catalogue values are full dimensions, centered on the authored pivot,
        matching rosebank_grid_layout's placement and district geometry tests.
        Shell footprints already carry world-axis conservative half-extents.
        """
        try:
            values = (*self.center, *self.half_extents, self.yaw_deg, *start, *end, clearance)
            if not all(math.isfinite(float(x)) for x in values) or clearance < 0 or min(self.half_extents) <= 0:
                return True
            angle = math.radians(self.yaw_deg)
            cosine, sine = math.cos(angle), math.sin(angle)
            def local(p):
                dx, dy = p[0] - self.center[0], p[1] - self.center[1]
                return dx * cosine + dy * sine, -dx * sine + dy * cosine
            a, b = local(start), local(end)
            lower, upper = 0.0, 1.0
            for i in (0, 1):
                radius = self.half_extents[i] + clearance
                delta = b[i] - a[i]
                if abs(delta) < 1e-9:
                    if abs(a[i]) > radius:
                        return False
                    continue
                enter, leave = sorted(((-radius - a[i]) / delta, (radius - a[i]) / delta))
                lower, upper = max(lower, enter), min(upper, leave)
                if lower > upper:
                    return False
            return True
        except (TypeError, ValueError, IndexError):
            return True


class ExplorationGeometry:
    def __init__(self, scenario):
        self.scenario = scenario
        self.boxes = []
        items = [*scenario.venues, *scenario.landmarks,
                 *(b for b in scenario.buildings if b.collision)]
        for item in items:
            dimensions = building_bbox(item.asset_key)
            self.boxes.append(SolidBox(tuple(item.position[:2]),
                                      tuple(dimensions[i] * abs(item.scale[i]) / 2 for i in (0, 1)),
                                      item.yaw_deg, getattr(item, 'venue_id', item.asset_key)))
        for footprint in plan_shell_footprints(scenario):
            self.boxes.append(SolidBox(footprint.position, footprint.half_extents, 0, footprint.actor_name))

    def clear(self, start, end):
        if not all(math.isfinite(x) for x in (*start, *end)):
            return False
        return not any(box.intersects(start, end) for box in self.boxes)
