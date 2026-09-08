import math
from dataclasses import replace
from unittest.mock import patch

import pytest

from benchmark.venue_meetup.exploration.frontage_smoke import street_start
from benchmark.venue_meetup.exploration.geometry import ExplorationGeometry, SolidBox
from benchmark.venue_meetup.exploration.layout_variant import build_exploration_scenario
from benchmark.venue_meetup.exploration.movement import handle
from benchmark.venue_meetup.navigation import Obstacle
from benchmark.venue_meetup.targeted_env import TargetedVenueEnv
from benchmark.venue_meetup.templates.rosebank_grid_playtest import build_3x3_scenario
from tests.venue_meetup.test_exploration import OfflineExplorationEnv


def test_finite_solid_box_boundaries_and_clear_pavement():
    box = SolidBox((0, 0), (100, 200))
    assert box.intersects((-500, 0), (500, 0))
    assert box.intersects((150, 0), (150, 0))
    assert not box.intersects((151, -500), (151, 500))
    assert not box.intersects((-500, 300), (-200, 300))
    assert box.intersects((0, 0), (0, 0))
    assert SolidBox((0, 0), (-1, 100)).intersects((1000, 0), (2000, 0))
    assert SolidBox((float('nan'), 0), (100, 100)).intersects((1000, 0), (2000, 0))


def test_rotated_corner_uses_obb_not_circumscribed_disc():
    box = SolidBox((0, 0), (300, 40), 45)
    assert box.intersects((-400, -400), (400, 400))
    assert not box.intersects((-300, 250), (-200, 350))
    # A segment crosses the narrow rotated wall perpendicular to its axis.
    assert box.intersects((-150, 150), (150, -150))


@pytest.mark.parametrize('builder', [build_3x3_scenario, build_exploration_scenario])
def test_all_measured_frontages_offer_visible_approach_and_block_facade(builder):
    env = OfflineExplorationEnv()
    env.scenario = builder(7)
    env._reset_exploration()
    geometry = env._exploration_geometry = ExplorationGeometry(env.scenario)
    for venue in env.scenario.venues:
        feature = next(f for f in env.interactions.features.values() if f.venue_id == venue.venue_id and f.kind == 'entrance')
        agent = next(a.agent_id for a in env.scenario.agents if a.zone_id == venue.zone_id)
        start = street_start(env.scenario.layout, feature.position)
        target = tuple(feature.position[i] + feature.outward[i] * 200 for i in (0, 1))
        assert geometry.clear(start, target), venue.venue_id
        assert geometry.clear(target, target), venue.venue_id
        assert not geometry.clear(target, venue.position[:2]), venue.venue_id
        env.positions[agent] = start
        env.yaws[agent] = math.degrees(math.atan2(feature.position[1] - start[1], feature.position[0] - start[0]))
        env.visible_ids[agent] = {feature.feature_id}
        obs = env._build_observations()[agent]
        ident = handle('approach_', feature.feature_id)
        assert any(m['affordance_id'] == ident for m in obs['local_moves'])
        assert not obs['nearby_interactables']
        assert env.local_navigation.resolve(agent, ident) is not None
        env.yaws[agent] += 10
        assert env.local_navigation.resolve(agent, ident) is None


def test_production_lifecycle_and_explicit_offline_fallback():
    env = OfflineExplorationEnv()
    env._obstacles = [Obstacle(0, 0, 1000)]
    assert not env.local_navigation.clear((-500, 0), (500, 0))
    with patch.object(TargetedVenueEnv, '_spawn_static_scene', return_value=None):
        env._spawn_static_scene()
    assert isinstance(env._exploration_geometry, ExplorationGeometry)
    assert env.local_navigation.clear((0, 0), (0, 0)) == env._exploration_geometry.clear((0, 0), (0, 0))
    old = env._exploration_geometry
    env.scenario = replace(env.scenario, seed=123)
    env.local_navigation.clear((0, 0), (0, 0))
    assert env._exploration_geometry is not old and env._exploration_geometry.scenario is env.scenario
    env._reset_exploration()
    assert env._exploration_geometry is None
