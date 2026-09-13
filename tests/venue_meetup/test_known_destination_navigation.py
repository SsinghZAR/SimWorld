import json
import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from benchmark.venue_meetup._core.comms import Message, ProximityRouter
from benchmark.venue_meetup.exploration.actions import ExplorationTurn
from benchmark.venue_meetup.exploration.destinations import KnownDestinations
from benchmark.venue_meetup.exploration.env import ExplorationEnv
from benchmark.venue_meetup.exploration.geometry import ExplorationGeometry, SolidBox
from benchmark.venue_meetup.exploration.layout_variant import build_exploration_scenario
from benchmark.venue_meetup.layout import DistrictLayout, WalkEdge, WalkNode
from benchmark.venue_meetup.targeted_env import TargetedVenueEnv
from benchmark.venue_meetup.timing import TimingConfig
from tests.venue_meetup.test_exploration import OfflineExplorationEnv


def make_env(**kwargs):
    env = OfflineExplorationEnv(**kwargs)
    env.scenario = build_exploration_scenario(7)
    env._reset_exploration()
    env._obstacles = []
    env._exploration_geometry = ExplorationGeometry(env.scenario)
    return env


def identify(env, agent, venue=None):
    venue = venue or env.scenario.venues[0]
    feature = next(f for f in env.interactions.features.values() if f.kind == 'nameplate' and f.venue_id == venue.venue_id)
    env.positions[agent] = tuple(feature.position[i] + feature.outward[i] * 400 for i in (0, 1))
    env.yaws[agent] = math.degrees(math.atan2(-feature.outward[1], -feature.outward[0]))
    env.visible_ids[agent] = {feature.feature_id}
    return env._build_observations()[agent]['memory']['known_destinations'][0]


def gateway(env, agent):
    spec = next(a for a in env.scenario.agents if a.agent_id == agent)
    env.positions[agent], env.yaws[agent] = spec.position[:2], spec.yaw_deg
    env.visible_ids[agent] = set()


def test_destination_discovery_is_private_and_not_a_notebook_claim():
    env = make_env()
    a, b = env.agent_ids
    assert env.reset()[a]['memory']['known_destinations'] == []
    marker = next(f for f in env.interactions.features.values() if f.kind == 'entrance')
    env.positions[a] = tuple(marker.position[i] + marker.outward[i] * 400 for i in (0, 1))
    env.yaws[a] = math.degrees(math.atan2(-marker.outward[1], -marker.outward[0]))
    env.visible_ids[a] = {marker.feature_id}
    assert env._build_observations()[a]['memory']['known_destinations'] == []
    env.remember_location(a, {'location_id': 'guess', 'name': 'Imaginary destination'})
    destination = identify(env, a)
    assert destination['provenance'] == 'observed' and destination['source'].startswith('feature_')
    assert not env.destinations.snapshot(b)
    text = json.dumps(destination)
    assert all(v.venue_id not in text for v in env.scenario.venues)
    assert not {'position', 'coordinates', 'waypoints', 'traits', 'permitted'} & destination.keys()
    env._reset_exploration()
    assert not env.destinations.snapshot(a)


@pytest.mark.parametrize('identifier', ['guess', 'venue_exploration_a3_restaurant', 'place_forged'])
def test_guesses_and_notes_do_not_unlock_navigation(identifier):
    env = make_env()
    a = env.agent_ids[0]
    before = dict(env.positions)
    _, rewards, _, info = env.step({a: {'action': 'NAVIGATE', 'target_location_id': identifier,
                                       'memory_updates': [{'location_id': identifier, 'name': 'Coral Restaurant'}]}})
    assert env.step_index == 1 and env.positions == before and rewards == {}
    assert info['actions'][a]['result'] == 'NAVIGATE_FAILED'


def test_paid_delivered_name_shares_route_reference_only_even_while_busy():
    env = make_env()
    a, b = env.agent_ids
    destination = identify(env, a)
    env.scheduler.start(b, ExplorationTurn(action='WAIT'), 3)
    assert not env.destinations.snapshot(b)
    observations, rewards, _, info = env.step({a: {'action': 'COMMUNICATE', 'message': f"Meet at {destination['name'].upper()}; it is perfect."}})
    shared = observations[b]['memory']['known_destinations'][0]
    assert env.step_index == 1 and b not in env.ready_agent_ids and rewards == {}
    assert shared['location_id'] == destination['location_id'] and shared['provenance'] == 'reported'
    assert shared['source'] == f'{a}:1'
    assert observations[b]['known_venue_evidence'] == {} and env.memory.notes[b] == {}
    assert observations[b]['memory']['observed_features'] == []
    assert not env._can_inspect_zone(b, env.scenario.venues[0])
    assert 'scores' not in info


@pytest.mark.parametrize('mode', ['disabled', 'dropped', 'truncated', 'claims', 'boundary'])
def test_only_actual_grounded_text_delivery_unlocks(mode):
    env = make_env(no_communication=mode == 'disabled')
    a, b = env.agent_ids
    destination = identify(env, a)
    if mode == 'dropped':
        env.bus.router = ProximityRouter(radius=1)
    text = destination['name']
    if mode == 'truncated':
        text = 'x' * 512 + ' ' + text
    if mode == 'claims':
        text = 'Hello'
    if mode == 'boundary':
        text = 'prefix' + text + 'suffix'
    env.step({a: {'action': 'COMMUNICATE', 'message': text,
                 'shared_facts': [{'venue_id': destination['location_id'], 'trait': 'open', 'value': True}]}})
    assert env.destinations.snapshot(b) == []


def test_post_action_sensing_cannot_retroactively_ground_a_message():
    env = make_env()
    a, b = env.agent_ids
    feature = next(f for f in env.interactions.features.values() if f.kind == 'nameplate')
    env.positions[a] = tuple(feature.position[i] + feature.outward[i] * 400 for i in (0, 1))
    env.yaws[a] = math.degrees(math.atan2(-feature.outward[1], -feature.outward[0]))
    env.visible_ids[a] = {feature.feature_id}  # No observation delivered yet.
    env.step({a: {'action': 'COMMUNICATE', 'message': feature.label}})
    assert env.destinations.snapshot(a) and not env.destinations.snapshot(b)
    env.step({a: {'action': 'COMMUNICATE', 'message': feature.label}})
    assert env.destinations.snapshot(b)


def test_registry_relay_and_ambiguous_names_use_frozen_sender_knowledge():
    registry = KnownDestinations(['a', 'b', 'c'])
    registry.observe('a', 'place_one', 'Cedar Cafe', 'internal_one', 'feature_1')
    old_b = registry.frozen('b')
    registry.receive(Message(sender='a', content='Cedar Cafe', step=1, delivered_to=['b']), registry.frozen('a'))
    registry.receive(Message(sender='b', content='Cedar Cafe', step=1, delivered_to=['c']), old_b)
    assert not registry.snapshot('c')
    registry.receive(Message(sender='b', content='PLACE_ONE', step=2, delivered_to=['c']), registry.frozen('b'))
    assert registry.snapshot('c')[0]['source'] == 'b:2'
    registry.observe('a', 'place_two', 'Cedar Cafe', 'internal_two', 'feature_2')
    assert len(registry.snapshot('b')) == 1
    registry.receive(Message(sender='a', content='Cedar Cafe', step=3, delivered_to=['b']), registry.frozen('a'))
    assert len(registry.snapshot('b')) == 1
    registry.receive(Message(sender='a', content='place_two', step=4, delivered_to=['b']), registry.frozen('a'))
    assert len(registry.snapshot('b')) == 2


def test_actual_pose_timed_route_busy_receipts_and_no_evidence_leak():
    env = make_env()
    a = env.agent_ids[0]
    destination = identify(env, a, env.scenario.venues[1])
    gateway(env, a)
    env.positions[a] = (-10500, 3900)  # Physical pose independent of stale node.
    env._agent_walk_nodes[a] = 'not_a_real_node'
    route = env.known_navigation.plan(a, env.destinations.resolve(a, destination['location_id']))
    assert len(route.chunks) == math.ceil(route.distance_cm / 4000) > 1
    for chunk in route.chunks:
        assert chunk
    observations, rewards, _, info = env.step({a: {'action': 'NAVIGATE', 'target_location_id': destination['location_id']}})
    assert a not in env.ready_agent_ids and rewards == {} and 'scores' not in info
    assert observations[a]['own_activity']['target_location_id'] == destination['location_id']
    with pytest.raises(ValueError, match='Only available'):
        env.step({a: {'action': 'WAIT'}})
    while a not in env.ready_agent_ids and not env.terminated:
        observations, _, _, info = env.step({})
    assert env.step_index == len(route.chunks)
    result = info['actions'][a]
    assert result['result'] == 'NAVIGATE_OK'
    assert observations[a]['last_action']['destination_name'] == destination['name']
    assert observations[a]['own_action_history']['recent'][-1]['action'] == 'NAVIGATE'
    assert observations[a]['known_venue_evidence'] == {}
    public = json.dumps({k: v for k, v in observations[a].items() if k != 'ego_view'})
    assert all(v.venue_id not in public for v in env.scenario.venues)


def test_nearby_frontage_return_and_already_arrived_cost_one_tick():
    env = make_env()
    a = env.agent_ids[0]
    destination = identify(env, a)
    venue = env.scenario.venues[0]
    source = next(f for f in env.interactions.features.values() if f.venue_id == venue.venue_id and f.kind == 'meeting_area')
    env.positions[a] = tuple(source.position[i] + source.outward[i] * 200 for i in (0, 1))
    assert not venue.region.contains(env.positions[a])
    route = env.known_navigation.plan(a, env.destinations.resolve(a, destination['location_id']))
    assert 0 < route.distance_cm < 2000 and len(route.chunks) == 1
    env.step({a: {'action': 'NAVIGATE', 'target_location_id': destination['location_id']}})
    assert venue.region.contains(env.positions[a])
    before = env.positions[a]
    route = env.known_navigation.plan(a, env.destinations.resolve(a, destination['location_id']))
    assert route.distance_cm == 0 and route.chunks == [[]]
    env.step({a: {'action': 'NAVIGATE', 'target_location_id': destination['location_id']}})
    assert env.step_index == 2 and env.positions[a] == before


def test_wall_routes_never_cut_solids_or_snap_from_distant_pose():
    env = make_env()
    a = env.agent_ids[0]
    destination = identify(env, a)
    venue = replace(env.scenario.venues[0], region=replace(env.scenario.venues[0].region, center=(3000, 0), radius=100))
    nodes = tuple(WalkNode(key, pos, 'sidewalk') for key, pos in [('s', (0, 0)), ('u', (0, 1000)), ('v', (3000, 1000)), ('g', (3000, 0))])
    frontage = replace(env.scenario.layout.frontages[0], approach_node_id='g', access_path=((3000, 0),))
    layout = DistrictLayout('wall_test', walk_nodes=nodes,
                            walk_edges=(WalkEdge('s', 'g', 3000), WalkEdge('s', 'u', 1000), WalkEdge('u', 'v', 3000), WalkEdge('v', 'g', 1000)),
                            frontages=(frontage,))
    env.scenario = replace(env.scenario, layout=layout, venues=[venue])
    box = SolidBox((1500, 0), (300, 600))
    env._exploration_geometry = SimpleNamespace(scenario=env.scenario, clear=lambda s, e: not box.intersects(s, e))
    env.positions[a] = (100, 0)
    route = env.known_navigation.plan(a, env.destinations.resolve(a, destination['location_id']))
    points = [env.positions[a], *(p for chunk in route.chunks for p in chunk)]
    assert all(not box.intersects(s, e) for s, e in zip(points, points[1:]))
    assert route.distance_cm > 3000
    env.positions[a] = (-5000, -5000)
    with pytest.raises(ValueError):
        env.known_navigation.plan(a, env.destinations.resolve(a, destination['location_id']))


def test_blockage_ends_known_travel_with_paid_generic_result():
    env = make_env()
    a = env.agent_ids[0]
    destination = identify(env, a, env.scenario.venues[1])
    gateway(env, a)
    env._walk_segment = lambda *args, **kwargs: (0, False)
    obs, rewards, _, info = env.step({a: {'action': 'NAVIGATE', 'target_location_id': destination['location_id']}})
    assert env.step_index == 1 and rewards == {}
    assert info['actions'][a]['result'] == 'NAVIGATE_BLOCKED'
    assert obs[a]['last_action']['target_location_id'] == destination['location_id']


def test_unfinished_navigation_does_not_complete_after_closing():
    env = make_env(timing=TimingConfig(starts_at='17:59'))
    a = env.agent_ids[0]
    destination = identify(env, a, env.scenario.venues[1])
    gateway(env, a)
    env.step({a: {'action': 'NAVIGATE', 'target_location_id': destination['location_id']}})
    obs, rewards, done, info = env.step({})
    assert done and rewards == {} and info['termination_reason'] == 'closing_deadline'
    assert a not in info['actions'] and obs[a]['own_activity']['status'] == 'busy'
    assert not obs[a]['own_action_history']['recent']


def test_navigate_parser_roundtrips_and_invalid_fields():
    for payload in ({'action': 'NAVIGATE'}, {'choice': 7}, {'action': 'NAVIGATE', 'choice': 7}):
        turn = ExplorationTurn.from_json({**payload, 'target_location_id': 'place_known'})
        assert turn.choice == 7 and not turn.action_error
        assert ExplorationTurn.from_json(json.dumps(turn.compact())).choice == 7
    assert ExplorationTurn.from_json({'action': 'NAVIGATE', 'choice': 5}).choice == -1
    assert ExplorationTurn.from_json({'action': 'NAVIGATE', 'target_location_id': []}).choice == -1


def test_production_route_guard_checks_actual_segment_and_restores_settings():
    env = make_env()
    a = env.agent_ids[0]
    destination = identify(env, a)
    env.scheduler.start(a, ExplorationTurn(action='NAVIGATE', target_location_id=destination['location_id']), 2,
                        {'known_destination': env.destinations.resolve(a, destination['location_id'])})
    settings = (env.walk_waypoint_radius, env.min_step_duration, env.max_step_duration)
    env.local_navigation.clear = lambda s, e: False
    with patch.object(TargetedVenueEnv, '_walk_segment', Mock(side_effect=AssertionError('must not move'))):
        assert ExplorationEnv._walk_segment(env, a, (0, 0), last_venue=None) == (0, False)
        assert ExplorationEnv._walk_segment(env, a, (0, 0), last_venue=env.scenario.venues[0]) == (0, True)
    env.local_navigation.clear = lambda s, e: True
    def fail(*args, **kwargs):
        assert env.walk_waypoint_radius <= 20 and env.min_step_duration <= .02
        raise RuntimeError('controller test')
    with patch.object(TargetedVenueEnv, '_walk_segment', fail), pytest.raises(RuntimeError, match='controller test'):
        ExplorationEnv._walk_segment(env, a, (0, 0), last_venue=None)
    assert settings == (env.walk_waypoint_radius, env.min_step_duration, env.max_step_duration)


def test_received_destination_does_not_grant_source_permission():
    env = make_env()
    a, b = env.agent_ids
    destination = identify(env, a)
    env.step({a: {'action': 'COMMUNICATE', 'message': destination['location_id']}})
    source = next(f for f in env.interactions.features.values() if f.venue_id == env.scenario.venues[0].venue_id and f.kind == 'hours')
    env.positions[b] = tuple(source.position[i] + source.outward[i] * 400 for i in (0, 1))
    env.yaws[b] = math.degrees(math.atan2(-source.outward[1], -source.outward[0]))
    env.visible_ids[b] = {source.feature_id}
    obs = env._build_observations()[b]
    assert obs['memory']['known_destinations'] and not obs['nearby_interactables'][0]['permitted']
    assert env.interactions.precheck(b, ExplorationTurn(action='INSPECT', target_interactable_id=source.feature_id))


def test_navigation_finishing_exactly_at_deadline_is_settled():
    env = make_env(timing=TimingConfig(starts_at='17:59'))
    a = env.agent_ids[0]
    destination = identify(env, a)
    gateway(env, a)
    route = env.known_navigation.plan(a, env.destinations.resolve(a, destination['location_id']))
    assert len(route.chunks) == 2
    env.step({a: {'action': 'NAVIGATE', 'target_location_id': destination['location_id']}})
    _, _, done, info = env.step({})
    assert done and info['actions'][a]['result'] == 'NAVIGATE_OK'
    assert a not in env.scheduler.pending
