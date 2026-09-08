"""Additional boundary controls independent of live-engine screenshots."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.venue_meetup.exploration.actions import ExplorationTurn
from benchmark.venue_meetup.exploration.features import ExplorationFeatures
from benchmark.venue_meetup.exploration.memory import DiscoveryMemory
from benchmark.venue_meetup.exploration.movement import bounded_endpoint
from benchmark.venue_meetup.generator import generate_scenario
from tests.venue_meetup.test_exploration import (
    OfflineExplorationEnv,
    configure_corridor,
)


def test_roof_or_facade_mask_does_not_unlock_nameplate_or_entrance():
    env = OfflineExplorationEnv()
    venue = env.scenario.venues[0]
    def frames(viewmode=None):
        result = {}
        for agent in env.agent_ids:
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            if viewmode == "object_mask":
                frame[1:25, 1:25] = venue.mask_color_rgb[::-1]
            result[agent] = frame
        return result
    env._capture_frames = frames
    observations = env.reset()
    for obs in observations.values():
        assert [feature["kind"] for feature in obs["visible_features"]] == ["building"]
        assert not obs["nearby_interactables"]
        assert all("venue_id" not in feature for feature in obs["visible_features"])
        assert env.interactions.names[venue.venue_id] not in str(obs["memory"])


def test_blocked_local_movement_never_finds_an_alternative_route():
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    configure_corridor(env, agent)
    offered = env.reset()[agent]["local_moves"][0]
    calls = []
    def blocked(aid, point, *, last_venue):
        calls.append(point)
        return 0, False
    env._walk_segment = blocked
    _, _, _, info = env.step({agent: ExplorationTurn(choice=6, target_affordance_id=offered["affordance_id"])})
    assert info["actions"][agent]["result"] == "LOCAL_MOVE_BLOCKED"
    assert calls == [(3000, 0)] and env.positions[agent] == (0, 0)


def test_local_distance_cap_and_stale_affordances():
    assert bounded_endpoint((0, 0), (10000, 0), 4000) == (4000, 0)
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    configure_corridor(env, agent)
    offered = env.reset()[agent]["local_moves"][0]
    env.positions[agent] = (1000, 0)
    assert env.local_navigation.resolve(agent, offered["affordance_id"]) is None


def test_notebook_updates_are_bounded_and_snapshots_cannot_modify_other_state():
    memory = DiscoveryMemory(["a", "b"])
    for index in range(64):
        assert memory.remember_location("a", {"name": f"Place {index}"}, tick=0, inbox=[])["status"] == "saved"
    assert memory.remember_location("a", {"name": "Overflow"}, tick=0, inbox=[])["status"] == "rejected"
    assert memory.remember_location("a", {"name": "Updated", "location_id": "note_1"}, tick=0, inbox=[])["status"] == "saved"
    snapshot = memory.snapshot("a")
    snapshot["location_notes"][0]["name"] = "Mutation"
    assert memory.notes["a"]["note_1"]["name"] == "Updated"
    assert memory.snapshot("b")["location_notes"] == []


def test_report_provenance_is_not_claim_verification():
    memory = DiscoveryMemory(["a", "b"])
    message = {"sender": "b", "step": 4, "content": "There may be a shop beyond the tower."}
    result = memory.remember_location("a", {"name": "Definitely a perfect shop", "description": "All needs met",
                                            "provenance": "reported", "source": "b:4"}, tick=5, inbox=[message])
    note = memory.notes["a"][result["location_id"]]
    assert note["source_record"]["content"] == message["content"]
    assert not note["claim_verified"]
    assert memory.observed["a"] == {}


def test_destinations_inside_controller_tolerance_are_not_offered_again():
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    configure_corridor(env, agent)
    env.positions[agent] = (2800, 0)
    options = env.local_navigation.options(agent, (2800, 0), 0, [("near_door", (2990, 0), "entrance")])
    assert not any(move["kind"] == "entrance" for move in options)
    assert all(move["distance_m"] > env.walk_waypoint_radius / 100 for move in options)


def test_live_observation_contains_no_runtime_reward_or_global_target_hints():
    env = OfflineExplorationEnv()
    before = deepcopy(env.positions)
    observations, rewards, _, info = env.step({env.agent_ids[0]: ExplorationTurn(memory_updates=[{"name": "Maybe here"}])})
    assert rewards == {} and "scores" not in info
    assert env.positions == before
    for observation in observations.values():
        assert not {"reward", "scores", "navigation", "coarse_map_path", "coarse_map_text"} & observation.keys()
    assert len(observations[env.agent_ids[0]]["memory"]["location_notes"]) == 1
    assert len(observations[env.agent_ids[1]]["memory"]["location_notes"]) == 0


@pytest.mark.parametrize("size", [3, 5, 7])
def test_feature_masks_and_names_are_unique_on_every_supported_scale(size):
    scenario = generate_scenario(seed=7, template_id=f"rosebank_grid_{size}x{size}_v0", hidden_profile=True)
    features = ExplorationFeatures(SimpleNamespace(scenario=scenario, agent_ids=[agent.agent_id for agent in scenario.agents]))
    colors = [feature.color for feature in features.features.values()]
    assert len(colors) == len(set(colors)) == 7 * len(scenario.venues)
    assert all(0 <= channel <= 255 for color in colors for channel in color)
    assert len(set(features.names.values())) == len(scenario.venues)
