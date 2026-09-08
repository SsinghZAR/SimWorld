import hashlib
import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from benchmark.venue_meetup.building_catalog import building_bbox
from benchmark.venue_meetup.exploration.layout_variant import (
    TEMPLATE_ID,
    build_exploration_scenario,
    exploration_plan,
)
from benchmark.venue_meetup.exploration.navigation_report import summarize_navigation
from benchmark.venue_meetup.generator import generate_scenario
from benchmark.venue_meetup.rosebank_roads import plan_rosebank_road_actors
from benchmark.venue_meetup.scoring import score_venue
from benchmark.venue_meetup.template_validation import collect_layout_errors
from benchmark.venue_meetup.templates.rosebank_grid_playtest import (
    build_scaled_scenario,
)
from benchmark.venue_meetup.varied_profiles import varied_profile
from tests.venue_meetup._district_geometry_oracle import (
    box_clear_of_routes,
    enabled_routes,
    item_bounds,
)
from tests.venue_meetup.test_exploration import OfflineExplorationEnv, place_at_source


@pytest.mark.parametrize('size,digest', [(3, 'a490e3e4d3edf965b2be5704325daf2c70f080e88cc52171ad30dd03413ea51a'),
    (5, '98664270e70c4c7b871ff8cb40fed5de2e15913dc2c61c1b3a92531cade1c268'),
    (7, 'd1eb4a2a65bea8405d7789b7aa3f582abe47e2756fe77451fe342aba2812899e'),
    (9, 'a847bf445bc8e81085769927f9fa6fa74c18b58a1805ff901022afb5d6b1194a')])
def test_archived_templates_unchanged(size, digest):
    # Full dataclass snapshots captured from committed7151ac8, before extraction.
    data = json.dumps(asdict(build_scaled_scenario(grid_size=size, seed=17)), sort_keys=True)
    assert hashlib.sha256(data.encode()).hexdigest() == digest


@pytest.mark.parametrize('seed', [7, 17, 31])
def test_balanced_layout_and_unique_profile(seed):
    scenario = varied_profile(generate_scenario(seed=seed, template_id=TEMPLATE_ID, hidden_profile=True))
    assert len([v for v in scenario.venues if not score_venue(v, scenario).hard_failures]) == 1
    assert [(s.block_id, s.side, s.frontage_offset_cm) for s in exploration_plan().venue_sites] == [
        ('A3', 'south', 0), ('A1', 'north', -1500), ('C3', 'south', 1500), ('C1', 'north', 0)]
    original = build_scaled_scenario(grid_size=3, seed=seed)
    assert [(a.position, a.yaw_deg, a.zone_id) for a in scenario.agents] == [(a.position, a.yaw_deg, a.zone_id) for a in original.agents]
    paths = [(a.walk_node_id, f.approach_node_id) for a in scenario.agents for f in scenario.layout.frontages]
    assert collect_layout_errors(scenario.layout, required_paths=paths) == []
    assert plan_rosebank_road_actors(scenario.layout)
    routes = enabled_routes(scenario.layout)
    for building in scenario.buildings:
        if building.collision:
            assert box_clear_of_routes(item_bounds(building, building_bbox), routes, clearance=200)
    assert {v.zone_id for v in scenario.venues} == {'zone_west', 'zone_east'}
    for zone in ('zone_west', 'zone_east'):
        assert sorted(v.region.center[1] for v in scenario.venues if v.zone_id == zone) == [-4300, 4300]


def test_generic_entrance_range_and_no_hidden_identity():
    env = OfflineExplorationEnv()
    agent, venue, feature = place_at_source(env, 'entrance')
    env.positions[agent] = tuple(feature.position[i] + feature.outward[i] * 4500 for i in (0, 1))
    env.visible_ids[agent].add(feature.feature_id)
    obs = env._build_observations()[agent]
    record = next(f for f in obs['visible_features'] if f['kind'] == 'entrance')
    assert record['label'] == 'entrance' and 'venue_id' not in record
    assert env.interactions.names[venue.venue_id] not in json.dumps({k: v for k, v in obs.items() if k != 'ego_view'})
    assert all(m['distance_m'] <= 40 for m in obs['local_moves'])
    # Spotting at45m does not create a beyond-budget approach.
    assert not any(m['kind'] == 'approach entrance' for m in obs['local_moves'])
    env.positions[agent] = tuple(feature.position[i] - feature.outward[i] * 400 for i in (0, 1))
    assert not any(f['kind'] == 'entrance' for f in env._build_observations()[agent]['visible_features'])


def test_nameplate_is_identity_only_and_landmarks_are_mask_gated():
    env = OfflineExplorationEnv()
    agent, _, feature = place_at_source(env, 'nameplate')
    env.visible_ids[agent].add(feature.feature_id)
    obs = env._build_observations()[agent]
    assert not obs['known_venue_evidence'] and not obs['nearby_interactables']
    landmark = env.scenario.landmarks[0]
    env.positions[agent] = (landmark.position[0] - 2000, landmark.position[1])
    env.yaws[agent] = 0
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    mask = frame.copy()
    records, sources, _ = env.interactions.sense(agent, env.positions[agent], 0, frame, mask)
    assert not any(f['kind'] == 'landmark' for f in records)
    mask[10:30, 10:30] = landmark.mask_color_rgb[::-1]
    records, sources, _ = env.interactions.sense(agent, env.positions[agent], 0, frame, mask)
    landmark_record = next(f for f in records if f['kind'] == 'landmark')
    assert landmark_record['label'] == landmark.visual_summary.split('.')[0]
    assert not sources and not any(f['kind'] in ('entrance', 'nameplate') for f in records)
    saved = env.memory.observed[agent][landmark_record['feature_id']]
    assert 'distance_m' not in saved and 'relative_angle_deg' not in saved


def test_diagnostics_count_busy_completion_once():
    trajectory = [
        {'step': 0, 'turns': {'a': {'choice': 3}}, 'observations': {'a': {'step': 0, 'visible_features': [
            {'kind': 'entrance'}, {'kind': 'nameplate', 'venue_id': 'place'}, {'kind': 'hours'}]}}},
        {'step': 1, 'turns': {}, 'info': {'actions': {'a': {'result': 'INSPECT_OK', 'completed_tick': 2}}}},
        {'step': 2, 'turns': {}, 'info': {'actions': {'a': {'result': 'INSPECT_OK', 'completed_tick': 2}}}},
    ]
    stats = summarize_navigation(trajectory)['agents']['a']
    assert stats['total_actions'] == 1 and stats['completed_actions'] == 1
    assert stats['first_successful_inspection_tick'] == 2
    assert stats['first_entrance_tick'] == stats['first_nameplate_tick'] == stats['first_source_tick'] == 0
    assert stats['distinct_named_venues'] == 1


def test_entrance_sign_is_small_and_above_source_sightlines():
    from benchmark.venue_meetup.exploration.features import entrance_blade_pose
    env = OfflineExplorationEnv()
    for feature in env.interactions.features.values():
        if feature.kind != 'entrance':
            continue
        assert feature.scale == (1.0, 1.1, .4)
        position, orientation, scale = entrance_blade_pose(feature)
        assert math.dist(position[:2], feature.position[:2]) == pytest.approx(25)
        assert scale == (1.0, 1.3, .15)
        assert position[2] - 256 * scale[0] / 2 > 300
        yaw = math.degrees(math.atan2(feature.outward[1], feature.outward[0]))
        assert orientation == (90, yaw + 180, 0)
        assert feature.actor_name.startswith('GEN_BP_')
