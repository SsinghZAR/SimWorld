import math
from dataclasses import replace

import pytest

from benchmark.venue_meetup.exploration.layout_variant import build_exploration_scenario
from benchmark.venue_meetup.exploration.prompt import build_exploration_prompt
from benchmark.venue_meetup.exploration.source_contract import (
    TRAIT_LABELS,
    source_legend,
)
from benchmark.venue_meetup.interactions import INTERACTION_KINDS
from benchmark.venue_meetup.templates.rosebank_grid_playtest import build_3x3_scenario
from tests.venue_meetup.test_exploration import OfflineExplorationEnv


@pytest.mark.parametrize('seed', [7, 17, 31])
def test_visible_source_coverage_is_static_without_hidden_values(seed):
    env = OfflineExplorationEnv()
    env.scenario = build_exploration_scenario(seed)
    env._reset_exploration()
    agent = env.agent_ids[0]
    venue = env.scenario.venues[0]
    for kind in INTERACTION_KINDS:
        feature = next(f for f in env.interactions.features.values() if f.venue_id == venue.venue_id and f.kind == kind.key)
        assert feature.label == kind.label
        env.positions[agent] = tuple(feature.position[i] + feature.outward[i] * 400 for i in (0, 1))
        env.yaws[agent] = math.degrees(math.atan2(-feature.outward[1], -feature.outward[0]))
        env.visible_ids[agent] = set()
        assert not env._build_observations()[agent]['nearby_interactables']
        env.visible_ids[agent] = {feature.feature_id}
        observation = env._build_observations()[agent]
        source = observation['nearby_interactables'][0]
        assert source['reveals_traits'] == list(kind.traits)
        assert 'venue_id' not in source and 'facts' not in source and 'evidence' not in source
        assert all(trait not in source for trait in kind.traits)
        assert not observation['known_venue_evidence']
        # Changing hidden truth changes no visible category metadata.
        changed = replace(venue, properties=replace(venue.properties, open=not venue.properties.open,
                                                    shelter=not venue.properties.shelter, capacity=99))
        env.scenario = replace(env.scenario, venues=[changed if v.venue_id == venue.venue_id else v for v in env.scenario.venues])
        assert env._build_observations()[agent]['nearby_interactables'][0] == source
        env.yaws[agent] += 180
        assert not env._build_observations()[agent]['nearby_interactables']


def test_category_legend_is_complete_neutral_and_arrival_is_explicit():
    legend = source_legend()
    for kind in INTERACTION_KINDS:
        assert kind.key in legend and kind.label in legend
        for trait in kind.traits:
            assert TRAIT_LABELS[trait] in legend
    assert not any(word in legend.lower() for word in ('first', 'should', 'recommend', 'partner', 'requirement', 'suitable'))
    prompt = build_exploration_prompt({})
    assert legend in prompt
    assert f'one outdoor information panel for each of the {len(INTERACTION_KINDS)} source categories along its frontage' in prompt
    assert 'not all panels appear in one view' in prompt
    assert 'No indoor interactions are implemented.' in prompt
    exterior_contract = prompt.split('Each candidate venue has', 1)[1].split('Names, types', 1)[0]
    assert not any(phrase in exterior_contract.lower() for phrase in ('should', 'first', 'recommend', 'turn left', 'turn right', 'suitable'))
    assert 'independently randomized' in prompt
    assert 'rendezvous reference is the visible entrance marker' in prompt
    assert 'reading positions, not meeting-position markers' in prompt
    assert 'arrived/reached_local_target' in prompt
    assert 'Disclose your needs' not in prompt
    assert 'Disclose your needs' in build_exploration_prompt({}, mode='cooperative')


def test_source_values_wait_until_paid_completion():
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    venue = env.scenario.venues[0]
    feature = next(f for f in env.interactions.features.values() if f.venue_id == venue.venue_id and f.kind == 'meeting_area')
    env.positions[agent] = tuple(feature.position[i] + feature.outward[i] * 400 for i in (0, 1))
    env.yaws[agent] = math.degrees(math.atan2(-feature.outward[1], -feature.outward[0]))
    env.visible_ids[agent] = {feature.feature_id}
    env.reset()
    observations, rewards, _, _ = env.step({agent: {'action': 'INSPECT', 'target_interactable_id': feature.feature_id}})
    assert rewards == {} and not observations[agent]['known_venue_evidence']
    observations, _, _, _ = env.step({})
    assert not observations[agent]['known_venue_evidence']
    observations, _, _, _ = env.step({})
    assert observations[agent]['known_venue_evidence']


def test_entrance_rendezvous_reference_and_neutral_landmark_names():
    env = OfflineExplorationEnv()
    env.scenario = build_exploration_scenario(7)
    env._reset_exploration()
    for venue in env.scenario.venues:
        features = [f for f in env.interactions.features.values() if f.venue_id == venue.venue_id]
        entrance = next(f for f in features if f.kind == 'entrance')
        target = tuple(entrance.position[i] + entrance.outward[i] * 200 for i in (0, 1))
        assert venue.region.contains(target)
        assert math.dist(target, venue.region.center) + 250 < venue.region.radius
        outside = [f.kind for f in features if f.kind in ('hours', 'meeting_area') and not venue.region.contains(
            tuple(f.position[i] + f.outward[i] * 200 for i in (0, 1)))]
        assert set(outside) == {'hours', 'meeting_area'}
    original = build_3x3_scenario(7)
    for previous, current in zip(original.landmarks, env.scenario.landmarks):
        assert replace(current, visual_summary=previous.visual_summary) == previous
        assert not current.visual_summary.startswith(('West ', 'East '))
    assert any(l.visual_summary.startswith('West ') for l in original.landmarks)
