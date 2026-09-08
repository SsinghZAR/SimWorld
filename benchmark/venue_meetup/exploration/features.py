"""Separately rendered prototype nameplates, entrance markers, and source panels."""

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np

from benchmark.venue_meetup.building_catalog import asset_path
from benchmark.venue_meetup.exploration.movement import handle, relative_angle
from benchmark.venue_meetup.interaction_runtime import InteractionRuntime
from benchmark.venue_meetup.interactions import (
    INTERACTION_RANGE_CM,
    KINDS_BY_KEY,
    InteractionPoint,
)


def mask_bounds(mask, color, minimum=40):
    ys, xs = np.where(np.all(mask[:, :, :3] == np.array(color[::-1]), axis=2))
    if len(xs) < minimum:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


@dataclass(frozen=True)
class Feature:
    feature_id: str
    venue_id: str
    kind: str
    position: tuple
    outward: tuple
    color: tuple
    label: str
    scale: tuple

    @property
    def actor_name(self):
        return f"GEN_BP_EXPLORE_{self.feature_id}"


def entrance_blade_pose(feature):
    """Small high marker above source sightlines, using the known table prop.

    Its measured 256cm local X dimension rotates vertically at pitch 90; with
    scale 1 its lower bound at z450 is 322cm, above the 180cm source panels.
    """
    yaw = math.degrees(math.atan2(feature.outward[1], feature.outward[0])) + 180
    return ((feature.position[0] + feature.outward[0] * 25,
             feature.position[1] + feature.outward[1] * 25, 450),
            (90, yaw, 0), (1.0, 1.3, .15))


class ExplorationFeatures(InteractionRuntime):
    def __init__(self, env):
        super().__init__(env)
        self.points = {}
        self.features = {}
        self.aliases = {venue.venue_id: handle("place_", (env.scenario.seed, venue.venue_id)) for venue in env.scenario.venues}
        self.reverse_aliases = {alias: ident for ident, alias in self.aliases.items()}
        names = ["Cedar", "Juniper", "Willow", "Copper", "Maple", "Iris", "Acacia", "Amber", "Olive", "Birch", "Coral", "Jade"]
        random.Random(env.scenario.seed + 813).shuffle(names)
        self.names = {venue.venue_id: f"{names[index % len(names)]} {venue.venue_type.replace('_', ' ').title()}"
                      for index, venue in enumerate(env.scenario.venues)}
        for index, venue in enumerate(env.scenario.venues):
            cx, cy = venue.region.center
            dx, dy = venue.position[0] - cx, venue.position[1] - cy
            length = math.hypot(dx, dy)
            nx, ny = (dx / length, dy / length) if length else (1, 0)
            outward = (-nx, -ny)
            kinds = [("nameplate", -150, 285), ("entrance", 150, 140),
                     ("hours", -950, 180), ("access", -500, 180),
                     ("services", 550, 180), ("meeting_area", 1000, 180)]
            for offset, (kind, tangent, z) in enumerate(kinds):
                fid = handle("feature_", (env.scenario.seed, venue.venue_id, kind))
                color_id = index * len(kinds) + offset
                color = (14 + 27 * (color_id % 8), 18 + 27 * ((color_id // 8) % 8), 211 - 27 * (color_id // 64))
                position = (round(cx + nx * 350 - ny * tangent, 2), round(cy + ny * 350 + nx * tangent, 2), z)
                source = KINDS_BY_KEY.get(kind)
                label = self.names[venue.venue_id] if kind == "nameplate" else source.label if source else kind.replace("_", " ")
                feature = Feature(fid, venue.venue_id, kind, position, outward, color, label,
                                  (1.0, 2.0 if kind == "nameplate" else 1.1, .4))
                self.features[fid] = feature
                if source:
                    self.points[fid] = InteractionPoint(fid, venue.venue_id, source, position,
                                                       math.degrees(math.atan2(ny, nx)) + 90, color, feature.scale)
        # Append separately: never change the original six features' colour stride.
        used_colors = {f.color for f in self.features.values()} | {
            item.mask_color_rgb for item in (*env.scenario.venues, *env.scenario.landmarks)}
        for index, venue in enumerate(env.scenario.venues):
            serial = index
            color = (245, 190, 31 + serial)
            while color in used_colors:
                serial += 1
                color = (245, 190 - serial // 225, 31 + serial % 225)
            used_colors.add(color)
            fid = handle('feature_', (env.scenario.seed, venue.venue_id, 'meeting_point'))
            self.features[fid] = Feature(fid, venue.venue_id, 'meeting_point',
                                         (*venue.region.center, 5), (0, 0), color,
                                         'Ground meeting point', (1.2, 1.2, .025))

    def spawn(self):
        uc = self.env.communicator.unrealcv
        for feature in self.features.values():
            # Supported neutral prop, used as a visible marker rather than a fake
            # traversable door. Image annotations supply controlled readable text.
            uc.spawn_bp_asset(asset_path("BP_Table_C"), feature.actor_name)
            uc.set_location(feature.position, feature.actor_name)
            yaw = math.degrees(math.atan2(feature.outward[1], feature.outward[0])) + 90
            uc.set_orientation((0, 0, 0) if feature.kind == 'meeting_point' else (90, yaw, 0), feature.actor_name)
            uc.set_scale(feature.scale, feature.actor_name)
            uc.set_color(feature.actor_name, feature.color)
            uc.set_collision(feature.actor_name, False)
            uc.set_movable(feature.actor_name, False)
            if feature.kind == 'entrance':
                # A projecting marker blade shares this physical entrance's
                # mask; it is neither a functional door nor a nameplate.
                blade = feature.actor_name + '_BLADE'
                position, orientation, scale = entrance_blade_pose(feature)
                uc.spawn_bp_asset(asset_path('BP_Table_C'), blade)
                uc.set_location(position, blade)
                uc.set_orientation(orientation, blade)
                uc.set_scale(scale, blade)
                uc.set_color(blade, feature.color)
                uc.set_collision(blade, False)
                uc.set_movable(blade, False)

    def visible(self, feature, position, yaw, mask):
        delta = (position[0] - feature.position[0], position[1] - feature.position[1])
        distance = math.hypot(*delta)
        limit = 2000 if feature.kind == 'meeting_point' else 6000 if feature.kind == 'entrance' else 3500 if feature.kind == 'nameplate' else INTERACTION_RANGE_CM
        # Do not read reverse faces through the prop or from above its facade.
        if distance > limit or sum(a * b for a, b in zip(delta, feature.outward)) < 0:
            return None
        if abs(relative_angle(position, yaw, feature.position)) > 70:
            return None
        return mask_bounds(mask, feature.color, 60 if feature.kind == "nameplate" else 40)

    def resolve(self, action):
        point = self.points.get(action.target_interactable_id)
        if point and action.target_venue_id in (None, self.aliases[point.venue_id]):
            return point
        return None

    def precheck(self, agent, action):
        point = self.points.get(action.target_interactable_id)
        if point is None or point.interaction_id not in self.env.memory.observed[agent]:
            return "Target unavailable; select a currently visible information source."
        if action.target_venue_id not in (None, self.aliases[point.venue_id]):
            return "Target unavailable; select a currently visible information source."
        venue = self.env.scenario.venue_by_id(point.venue_id)
        if not self.env._can_inspect_zone(agent, venue):
            return "This source has a fixed inspection permission for this episode. Changing position does not grant permission; movement and meeting here remain allowed."
        kin = self.env.get_kinematic_state(agent)
        position = (kin["position"].x, kin["position"].y)
        if self.visible(self.features[point.interaction_id], position, kin["yaw_deg"], self.env._capture_frames("object_mask")[agent]) is None:
            return "Target unavailable; select a currently visible information source."
        return None

    def sense(self, agent, position, yaw, frame, mask, *, remember=True):
        records, sources, approaches = [], [], []
        named = {f.venue_id for f in self.features.values() if f.kind == 'nameplate'
                 and (f.feature_id in self.env.memory.observed[agent] or self.visible(f, position, yaw, mask) is not None)}
        for landmark in self.env.scenario.landmarks:
            bounds = mask_bounds(mask, landmark.mask_color_rgb, 150)
            if bounds is None or abs(relative_angle(position, yaw, landmark.position)) > 70:
                continue
            label = landmark.visual_summary.split('.')[0]
            records.append({'feature_id': handle('landmark_', landmark.landmark_id), 'kind': 'landmark',
                            'label': label, 'distance_m': round(math.dist(position, landmark.position[:2]) / 100, 1),
                            'relative_angle_deg': round(relative_angle(position, yaw, landmark.position))})
            x1, y1, _, _ = bounds
            cv2.putText(frame, label, (max(0, min(x1, frame.shape[1] - 220)), max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (80, 230, 255), 1, cv2.LINE_AA)
        # Building visibility conveys a generic feature, not the hidden venue name.
        for venue in self.env.scenario.venues:
            bounds = mask_bounds(mask, venue.mask_color_rgb, 150)
            if bounds:
                record = {"feature_id": handle("building_", venue.venue_id), "kind": "building",
                          "label": "Building facade or silhouette"}
                records.append(record)
        for fid, feature in self.features.items():
            bounds = self.visible(feature, position, yaw, mask)
            if bounds is None:
                continue
            alias = self.aliases[feature.venue_id]
            record = {"feature_id": fid, "kind": feature.kind, "label": feature.label,
                      "distance_m": round(math.dist(position, feature.position[:2]) / 100, 1),
                      "relative_angle_deg": round(relative_angle(position, yaw, feature.position))}
            if feature.venue_id in named:
                record['venue_id'] = alias
            if feature.kind == 'meeting_point':
                record['meeting_radius_m'] = self.env.scenario.venue_by_id(feature.venue_id).region.radius / 100
            records.append(record)
            x1, y1, x2, y2 = bounds
            cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 230, 255), 2)
            cv2.putText(frame, feature.label, (max(0, min(x1, frame.shape[1] - 220)), max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, feature.label, (max(0, min(x1, frame.shape[1] - 220)), max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (80, 230, 255), 1, cv2.LINE_AA)
            # A local stopping point lies on the outward side of the visible panel.
            target = tuple(feature.position[i] + feature.outward[i] * 200 for i in range(2))
            approaches.append((fid, target, f"approach {feature.label}"))
            if fid in self.points:
                point = self.points[fid]
                sources.append({"interaction_id": fid, "kind": feature.kind,
                                **({'venue_id': alias} if feature.venue_id in named else {}),
                                "label": point.kind.label, "duration_ticks": point.kind.ticks,
                                'reveals_traits': list(point.kind.traits),
                                "visible": True,
                                "permitted": self.env._can_inspect_zone(agent, self.env.scenario.venue_by_id(feature.venue_id)),
                                "checked": any(item["interaction_id"] == fid for item in self.history[agent])})
        if remember:
            for record in records:
                self.env.memory.observe(agent, record, self.env.step_index)
        return records, sources, approaches
