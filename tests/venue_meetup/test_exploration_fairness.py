import json

import pytest

from benchmark.venue_meetup.exploration.actions import ACTION_NAMES, ExplorationTurn
from benchmark.venue_meetup.exploration.corridors import CorridorSegment
from benchmark.venue_meetup.exploration.history import EpisodeHistory
from benchmark.venue_meetup.exploration.pedestrians import plan_pedestrian_bypass
from tests.venue_meetup.test_exploration import (
    OfflineExplorationEnv,
    configure_corridor,
    place_at_source,
)


@pytest.mark.parametrize('choice,name', list(enumerate(ACTION_NAMES)))
def test_named_and_archived_actions(choice, name):
    assert ExplorationTurn.from_json({'action': name}).choice == choice
    assert ExplorationTurn.from_json({'choice': choice}).choice == choice
    assert ExplorationTurn.from_json(ExplorationTurn(action=name)).choice == choice
    for payload in ({'action': name}, {'choice': choice}, {'action': name, 'choice': choice}):
        turn = ExplorationTurn(**payload)
        assert turn.choice == choice and turn.action == name
        for transport in (turn, turn.compact(), json.dumps(turn.compact())):
            parsed = ExplorationTurn.from_json(transport)
            assert parsed.choice == choice and parsed.action == name and not parsed.action_error


@pytest.mark.parametrize('payload', [{'action': 'UNKNOWN'}, {'action': None}, {'action': 'LOOK', 'choice': 0},
                                    {'choice': 8}, {'choice': 'x'}, {'choice': True}])
def test_invalid_action_is_paid_failure(payload):
    assert ExplorationTurn.from_json(ExplorationTurn.from_json(payload).compact()).choice == -1
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    observations, rewards, _, info = env.step({agent: payload})
    assert env.step_index == 1 and rewards == {} and 'scores' not in info
    assert info['actions'][agent]['result'] == 'ACTION_FAILED'
    assert observations[agent]['own_action_history']['recent'][0]['result']['completed_tick'] == 1
    assert observations[agent]['own_action_history']['recent'][0]['action'] == 'INVALID'
    direct = ExplorationTurn(**payload)
    for _ in range(3):
        assert direct.choice == -1 and direct.action_error
        direct = ExplorationTurn.from_json(json.dumps(direct.compact()))


def test_history_completion_and_reset_private():
    env = OfflineExplorationEnv()
    agent, _, feature = place_at_source(env)
    env.visible_ids[agent].add(feature.feature_id)
    env.reset()
    obs, _, _, _ = env.step({agent: {'action': 'INSPECT', 'target_interactable_id': feature.feature_id}})
    assert not obs[agent]['own_action_history']['recent']
    obs, _, _, _ = env.step({})
    receipts = obs[agent]['own_action_history']['recent']
    assert len(receipts) == 1 and receipts[0]['result']['completed_tick'] == 2
    assert receipts[0]['action'] == 'INSPECT'
    assert env.scenario.venues[0].venue_id not in json.dumps(receipts)
    assert all(x['action'] == 'WAIT' for x in obs[env.agent_ids[1]]['own_action_history']['recent'])
    env._reset_exploration()
    assert not env.histories[agent].snapshot()['recent']


@pytest.mark.parametrize('disabled', [False, True])
def test_own_chat_visibility_and_delivery(disabled):
    env = OfflineExplorationEnv(no_communication=disabled)
    agent, other = env.agent_ids
    obs, _, _, _ = env.step({agent: {'action': 'COMMUNICATE', 'message': 'Private need'}})
    sent = obs[agent]['group_chat'][0]
    assert sent['content'] == 'Private need' and sent['delivered'] is (not disabled)
    assert not env.bus.inboxes[agent]
    assert bool(obs[other]['group_chat']) is (not disabled)
    assert 'claims' not in sent


def test_bounded_history_counts_and_movement_feedback():
    history = EpisodeHistory(limit=2)
    for tick in range(4):
        history.complete({'action': 'WAIT'}, {'result': 'WAIT', 'completed_tick': tick}, 0, 0, 0)
    assert len(history.snapshot()['recent']) == 2
    assert history.snapshot()['older_action_outcomes'][0]['count'] == 2
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    configure_corridor(env, agent)
    move = env.reset()[agent]['local_moves'][0]
    obs, _, _, _ = env.step({agent: {'action': 'MOVE_LOCAL', 'target_affordance_id': move['affordance_id']}})
    assert obs[agent]['last_action']['moved_distance_m'] == 30
    receipt = obs[agent]['own_action_history']['recent'][0]
    assert receipt['displacement_m'] == 30
    assert 'affordance_id' not in json.dumps(receipt)


def plan(start=(0, 0), end=(3000, 0), pawn=(71, 0), width=450, clear=lambda a, b: True):
    corridor = CorridorSegment((0, 0), (4000, 0), 'street', width)
    return plan_pedestrian_bypass(start, (end,), (pawn,), corridor, clear)


def test_head_on_bypass_and_cap():
    result = plan()
    assert result.bypass and not result.blocked
    assert max(abs(p[1]) for p in result.waypoints) == 150
    assert result.distance_cm <= 4000 and result.reached_target
    long = plan(end=(4000, 0))
    assert long.bypass and long.distance_cm <= 4000 and not long.reached_target
    assert long.waypoints[-1][0] <= 4000
    reverse = plan(start=(3000, 0), end=(0, 0), pawn=(2929, 0))
    assert reverse.bypass and reverse.waypoints[0][1] == 150


def test_clear_narrow_static_and_no_branch():
    clear = plan(pawn=(71, 900))
    assert clear.waypoints == ((3000, 0),) and not clear.bypass
    assert plan(width=150).blocked
    assert plan(clear=lambda a, b: False).blocked
    assert plan_pedestrian_bypass((0, 0), ((3000, 0),), ((71, 0),), None, lambda a, b: True).blocked


def test_settings_restored_after_controller_error():
    env = OfflineExplorationEnv()
    agent, other = env.agent_ids
    configure_corridor(env, agent)
    env.positions[other] = (71, 0)
    env.reset()
    move = next(iter(env.local_navigation.offered[agent].values()))
    from dataclasses import replace
    move = replace(move, corridor=replace(move.corridor, half_width_cm=450))
    settings = (env.speed, env.walk_waypoint_radius, env.min_step_duration, env.max_step_duration)
    def fail(*args, **kwargs):
        raise RuntimeError('test failure')
    env._walk_segment = fail
    with pytest.raises(RuntimeError):
        env.local_navigation.execute(agent, move)
    assert settings == (env.speed, env.walk_waypoint_radius, env.min_step_duration, env.max_step_duration)


def test_normal_cap_reserve_preserves_short_endpoints():
    clear = lambda a, b: True
    result = plan_pedestrian_bypass((3475, 3800), ((3800, 3800), (7475, 3800)), (), None, clear)
    assert result.waypoints == ((3800, 3800), (7375, 3800))
    assert result.distance_cm == 3900 and not result.reached_target and not result.bypass
    short = plan_pedestrian_bypass((3475, 3800), ((3800, 3800),), (), None, clear)
    assert short.waypoints == ((3800, 3800),) and short.reached_target
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    from benchmark.venue_meetup.exploration.movement import LocalMove
    env.positions[agent] = (3475, 3800)
    env.positions[env.agent_ids[1]] = (-10000, -10000)
    move = LocalMove('test', ((3800, 3800), (7475, 3800)), 'sidewalk', 4000)
    settings = (env.speed, env.walk_waypoint_radius, env.min_step_duration, env.max_step_duration)
    original_walk = env._walk_segment
    def checked_walk(*args, **kwargs):
        assert env.speed == settings[0]
        assert env.walk_waypoint_radius == 20
        assert env.min_step_duration <= .02
        return original_walk(*args, **kwargs)
    env._walk_segment = checked_walk
    result = env.local_navigation.execute(agent, move)
    assert result['result'] == 'LOCAL_MOVE_OK' and not result['reached_local_target']
    assert result['moved_cm'] == 3900 and env.positions[agent] == (7375, 3800)
    assert settings == (env.speed, env.walk_waypoint_radius, env.min_step_duration, env.max_step_duration)


def test_smoke_accepts_selected_connector_but_rejects_branch_or_wall():
    from benchmark.venue_meetup.exploration.pedestrian_smoke import (
        follows_selected_move,
    )
    start = (3475, 3800)
    waypoints = ((3800, 3800), (7475, 3800))
    clear = lambda a, b: True
    assert follows_selected_move(start, waypoints, (start,), clear)
    assert follows_selected_move(start, waypoints, (start, (3800, 3800), (7470, 3800)), clear)
    assert follows_selected_move(start, waypoints, (start, (3475, 3650), (7000, 3650), (7470, 3800)), clear)
    assert not follows_selected_move(start, waypoints, (start, (3800, 4100)), clear)
    assert not follows_selected_move(start, waypoints, (start, (7800, 3800)), clear)
    assert not follows_selected_move(start, waypoints, (start, (3800, 3800)), lambda a, b: False)


@pytest.mark.parametrize('distance', [3999.9, 3950, 4000, 3900, 3000])
def test_near_cap_reserve_interval(distance):
    result = plan_pedestrian_bypass((0, 0), ((distance, 0),), (), None, lambda a, b: True)
    assert result.distance_cm == min(distance, 3900)
    assert result.waypoints[-1] == (min(distance, 3900), 0)
    assert result.reached_target is (distance <= 3900)
