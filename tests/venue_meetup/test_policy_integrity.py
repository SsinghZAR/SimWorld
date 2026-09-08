import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmark.venue_meetup import run_venue_eval as runner
from benchmark.venue_meetup._core.action_space import VenueAgentTurn
from benchmark.venue_meetup.exploration import env as exploration_env
from benchmark.venue_meetup.exploration.actions import ExplorationTurn
from tests.venue_meetup.test_exploration import OfflineExplorationEnv


def test_m3_enabled_rejected_before_backend_or_client(monkeypatch, tmp_path):
    args = runner.build_parser().parse_args(['--policy', 'minimax', '--reasoning', 'enabled'])
    monkeypatch.setattr(runner, 'UnrealCV', Mock(side_effect=AssertionError('backend touched')))
    monkeypatch.setattr(runner, 'VenueMeetupPolicy', Mock(side_effect=AssertionError('client touched')))
    with pytest.raises(ValueError, match='adaptive or disabled'):
        runner.run_case(args, None, tmp_path, ablation='main')
    with pytest.raises(ValueError, match='adaptive or disabled'):
        runner.make_policy(args)


@pytest.mark.parametrize('provider,model,mode', [('minimax', 'MiniMax-M3', 'adaptive'),
    ('minimax', 'MiniMax-M3', 'disabled'), ('other', 'MiniMax-M3', 'enabled'),
    ('minimax', 'other-model', 'enabled')])
def test_validation_does_not_guess_other_model_support(provider, model, mode):
    runner.validate_policy_configuration(SimpleNamespace(policy='minimax', provider=provider, model=model, reasoning=mode))


@pytest.mark.parametrize('record,abort', [
    ({'raw_response': None}, True), ({'error': 'provider diagnostic'}, True),
    ({'raw_response': 'unparsed'}, True), ({'raw_response': {'action': 'WAIT'}}, False),
    ({'raw_response': {'action': 'UNKNOWN'}}, False), ({'baseline': 'scripted'}, False),
    ({'raw_response': VenueAgentTurn(choice=0)}, False),
])
def test_policy_integrity_before_step_preserves_incomplete_records(monkeypatch, tmp_path, record, abort):
    env = OfflineExplorationEnv()
    env.disconnect = Mock()
    env.step = Mock(side_effect=RuntimeError('reached environment step'))
    monkeypatch.setattr(runner, 'UnrealCV', Mock())
    monkeypatch.setattr(runner, 'Communicator', Mock())
    monkeypatch.setattr(exploration_env, 'ExplorationEnv', lambda *a, **kw: env)
    monkeypatch.setattr(runner, 'with_rendered_coarse_map', lambda scenario, path: scenario)
    record = {'agent_id': env.agent_ids[0], **record}
    policy = SimpleNamespace(act_all=lambda observations: ({env.agent_ids[0]: ExplorationTurn()}, [record]))
    monkeypatch.setattr(runner, 'make_policy', lambda *a, **kw: policy)
    args = runner.build_parser().parse_args(['--protocol', 'exploration', '--walk'])
    with pytest.raises(RuntimeError, match='incomplete' if abort else 'reached environment step'):
        runner.run_case(args, env.scenario, tmp_path, ablation='main')
    if abort:
        env.step.assert_not_called()
        assert env.step_index == 0
        failure = json.loads((tmp_path / 'policy_failure.json').read_text())
        assert failure['status'] == 'incomplete' and failure['tick'] == 0
        assert 'provider diagnostic' not in json.dumps(failure)
        rows = [json.loads(line) for line in (tmp_path / 'model_responses.jsonl').read_text().splitlines()]
        assert rows[0]['agent_id'] == record['agent_id']
        assert not (tmp_path / 'metadata.json').exists()
        assert not (tmp_path / 'summary.json').exists()
    else:
        env.step.assert_called_once()
        assert not (tmp_path / 'policy_failure.json').exists()
