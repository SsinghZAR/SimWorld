import json

import pytest

from benchmark.venue_meetup.exploration.actions import ExplorationTurn
from tests.venue_meetup.test_exploration import OfflineExplorationEnv


@pytest.mark.parametrize('field,value', [
    ('angle', 'PRIVATE_BAD_VALUE'), ('duration', 'PRIVATE_BAD_VALUE'),
    ('direction', 'PRIVATE_BAD_VALUE'), ('clockwise', 'PRIVATE_BAD_VALUE'),
    ('angle', {'private': 'PRIVATE_BAD_VALUE'}), ('duration', [1]),
    ('target_affordance_id', {'private': 'PRIVATE_BAD_VALUE'}),
    ('target_interactable_id', ['PRIVATE_BAD_VALUE']), ('reasoning', {'private': 'PRIVATE_BAD_VALUE'}),
    ('angle', float('nan')), ('angle', float('inf')), ('duration', -float('inf')),
    ('direction', float('inf')), ('choice', float('nan')), ('direction', 10 ** 400),
])
def test_malformed_json_fields_are_paid_safe_failures(field, value):
    payload = {'action': 'LOOK', field: value}
    action = ExplorationTurn.from_json(json.dumps(payload))
    assert action.choice == -1 and action.action_error
    assert 'PRIVATE_BAD_VALUE' not in action.action_error
    for _ in range(2):
        action = ExplorationTurn.from_json(json.dumps(action.compact()))
        assert action.choice == -1 and action.action_error
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    observations, rewards, _, info = env.step({agent: payload})
    assert env.step_index == 1 and rewards == {} and 'scores' not in info
    assert info['actions'][agent]['result'] == 'ACTION_FAILED'
    assert 'PRIVATE_BAD_VALUE' not in json.dumps(observations[agent]['own_action_history'])


def test_invalid_fields_preserve_normalized_free_memory_updates():
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    payload = {'action': 'LOOK', 'angle': 'bad', 'memory_updates': [None, {'name': 'Own note'}]}
    _, _, _, info = env.step({agent: payload})
    assert info['actions'][agent]['result'] == 'ACTION_FAILED'
    assert env.step_index == 1 and len(env.memory.notes[agent]) == 1
    assert ExplorationTurn.from_json({'action': 'WAIT', 'memory_updates': {'bad': 'container'}}).memory_updates == []


@pytest.mark.parametrize('name,choice', [('WAIT', 0), ('LOOK', 2), ('MOVE_LOCAL', 6)])
def test_valid_actions_and_direct_constructor_safety(name, choice):
    turn = ExplorationTurn.from_json({'action': name, 'angle': 90})
    assert turn.choice == choice and not turn.action_error
    assert ExplorationTurn.from_json(turn.compact()).choice == choice
    with pytest.raises(ValueError):
        ExplorationTurn(action='LOOK', angle=float('nan'))


def test_unknown_name_stays_paid_invalid():
    turn = ExplorationTurn.from_json({'action': 'UNKNOWN'})
    assert turn.choice == -1 and turn.action_error
