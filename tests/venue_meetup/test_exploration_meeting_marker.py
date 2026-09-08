import math

from benchmark.venue_meetup.exploration.actions import ExplorationTurn
from benchmark.venue_meetup.exploration.geometry import ExplorationGeometry
from benchmark.venue_meetup.exploration.layout_variant import build_exploration_scenario
from benchmark.venue_meetup.exploration.movement import handle
from tests.venue_meetup.test_exploration import OfflineExplorationEnv


def marker_env():
    env = OfflineExplorationEnv()
    env.scenario = build_exploration_scenario(31)
    env._reset_exploration()
    env._exploration_geometry = ExplorationGeometry(env.scenario)
    return env


def test_existing_feature_geometry_and_colors_are_unchanged():
    env = marker_env()
    assert len(env.interactions.points) == 4 * len(env.scenario.venues)
    kinds = [('nameplate', -150, 285), ('entrance', 150, 140), ('hours', -950, 180),
             ('access', -500, 180), ('services', 550, 180), ('meeting_area', 1000, 180)]
    for index, venue in enumerate(env.scenario.venues):
        cx, cy = venue.region.center
        dx, dy = venue.position[0] - cx, venue.position[1] - cy
        length = math.hypot(dx, dy)
        nx, ny = dx / length, dy / length
        for offset, (kind, tangent, z) in enumerate(kinds):
            fid = handle('feature_', (env.scenario.seed, venue.venue_id, kind))
            f = env.interactions.features[fid]
            assert f.position == (round(cx + nx * 350 - ny * tangent, 2), round(cy + ny * 350 + nx * tangent, 2), z)
            color_id = index * 6 + offset
            assert f.color == (14 + 27 * (color_id % 8), 18 + 27 * ((color_id // 8) % 8), 211 - 27 * (color_id // 64))
            assert f.scale == (1, 2 if kind == 'nameplate' else 1.1, .4)
    colors = [f.color for f in env.interactions.features.values()]
    assert len(colors) == len(set(colors))
    assert not set(colors) & {v.mask_color_rgb for v in (*env.scenario.venues, *env.scenario.landmarks)}


def test_marker_exact_center_current_mask_range_and_fov():
    env = marker_env()
    agent = env.agent_ids[0]
    venue = env.scenario.venues[0]
    f = next(f for f in env.interactions.features.values() if f.venue_id == venue.venue_id and f.kind == 'meeting_point')
    assert f.position == (*venue.region.center, 5) and f.outward == (0, 0)
    assert f.scale == (1.2, 1.2, .025)
    env.positions[agent] = (f.position[0] - 1000, f.position[1])
    env.yaws[agent] = 0
    assert not any(x['kind'] == 'meeting_point' for x in env._build_observations()[agent]['visible_features'])
    env.visible_ids[agent] = {f.feature_id}
    obs = env._build_observations()[agent]
    record = next(x for x in obs['visible_features'] if x['kind'] == 'meeting_point')
    assert record['distance_m'] == 10 and record['meeting_radius_m'] == venue.region.radius / 100
    assert set(record) == {'feature_id', 'kind', 'label', 'distance_m', 'relative_angle_deg', 'meeting_radius_m'}
    assert not obs['nearby_interactables'] and f.feature_id not in env.interactions.points
    assert env.interactions.precheck(agent, ExplorationTurn(action='INSPECT', target_interactable_id=f.feature_id))
    ident = handle('approach_', f.feature_id)
    move = env.local_navigation.resolve(agent, ident)
    assert move.waypoints[-1] == venue.region.center and venue.region.contains(move.waypoints[-1])
    saved = env.memory.observed[agent][f.feature_id]
    assert 'distance_m' not in saved and 'relative_angle_deg' not in saved
    for distance, yaw in ((2001, 0), (1000, 180)):
        env.positions[agent] = (f.position[0] - distance, f.position[1])
        env.yaws[agent] = yaw
        assert not any(x['kind'] == 'meeting_point' for x in env._build_observations()[agent]['visible_features'])
    # Floor markers have no facade-facing restriction: opposite side is valid.
    env.positions[agent] = (f.position[0] + 1000, f.position[1])
    env.yaws[agent] = 180
    assert any(x['kind'] == 'meeting_point' for x in env._build_observations()[agent]['visible_features'])
