"""Privacy, free-memory, local-routing and scheduler regression tests."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark.venue_meetup.exploration.actions import ExplorationTurn
from benchmark.venue_meetup.exploration.env import ExplorationEnv
from benchmark.venue_meetup.generator import generate_scenario
from benchmark.venue_meetup.layout import DistrictLayout, WalkEdge, WalkNode
from benchmark.venue_meetup.timing import TimingConfig
from benchmark.venue_meetup.varied_profiles import varied_profile
from tests.venue_meetup._targeted_adapter import OfflineTargetedEnv


class OfflineExplorationEnv(ExplorationEnv):
    def __init__(self, **kwargs):
        scenario = varied_profile(generate_scenario(seed=7, template_id="rosebank_grid_3x3_v0", hidden_profile=True))
        super().__init__(SimpleNamespace(), scenario, info_partition="spatial", navigate_mode="walk", **kwargs)
        self.positions = {agent.agent_id: tuple(agent.position[:2]) for agent in scenario.agents}
        self.yaws = {agent.agent_id: agent.yaw_deg for agent in scenario.agents}
        self.visible_ids = {agent: set() for agent in self.agent_ids}

    get_agent_state = OfflineTargetedEnv.get_agent_state
    _actor_xy = OfflineTargetedEnv._actor_xy
    get_kinematic_state = OfflineTargetedEnv.get_kinematic_state
    _walk_segment = OfflineTargetedEnv._walk_segment
    _face_point = OfflineTargetedEnv._face_point
    _settle_camera_after_turn = OfflineTargetedEnv._settle_camera_after_turn

    def reset(self):
        return self._build_observations()

    def _capture_frames(self, viewmode=None):
        frames = {}
        for agent in self.agent_ids:
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            if viewmode == "object_mask":
                for index, fid in enumerate(sorted(self.visible_ids[agent])):
                    frame[40:60, index * 24:index * 24 + 20] = self.interactions.features[fid].color[::-1]
            frames[agent] = frame
        return frames

    def execute_action(self, agent, action):
        if action.choice == 2:
            self.yaws[agent] += (-1 if action.clockwise else 1) * action.angle
        return {"result": "WAIT" if action.choice == 0 else "TURN_OK"}


def place_at_source(env, kind="access"):
    agent = env.agent_ids[0]
    venue = next(v for v in env.scenario.venues if v.zone_id == env.scenario.agents[0].zone_id)
    feature = next(f for f in env.interactions.features.values() if f.venue_id == venue.venue_id and f.kind == kind)
    env.positions[agent] = tuple(feature.position[i] + feature.outward[i] * 400 for i in range(2))
    env.yaws[agent] = math.degrees(math.atan2(-feature.outward[1], -feature.outward[0]))
    return agent, venue, feature


def test_initial_observation_has_no_global_directory_or_hidden_ids():
    env = OfflineExplorationEnv()
    observations = env.reset()
    for observation in observations.values():
        public = {key: value for key, value in observation.items() if key != "ego_view"}
        assert not {"candidate_venues", "navigation", "landmarks", "coarse_map_path", "known_venue_facts"} & public.keys()
        serialized = json.dumps(public)
        assert all(v.venue_id not in serialized for v in env.scenario.venues)
        assert public["visible_features"] == []
        assert public["memory"]["observed_features"] == []
        assert public["nearby_interactables"] == []
        assert not public["known_venue_evidence"]


def test_visibility_discovery_is_private_and_nameplate_does_not_reveal_sources():
    env = OfflineExplorationEnv()
    agent, venue, feature = place_at_source(env, "nameplate")
    env.visible_ids[agent].add(feature.feature_id)
    observations = env.reset()
    assert [x["kind"] for x in observations[agent]["visible_features"]] == ["nameplate"]
    assert not observations[agent]["nearby_interactables"]
    assert not observations[env.agent_ids[1]]["memory"]["observed_features"]
    env.visible_ids[agent].clear()
    env.positions[agent] = (100000, 100000)
    observation = env._build_observations()[agent]
    assert not observation["visible_features"]
    remembered = observation["memory"]["observed_features"][0]
    assert remembered["label"] == env.interactions.names[venue.venue_id]
    assert "distance_m" not in remembered and "relative_angle_deg" not in remembered


def test_source_cannot_be_inspected_from_hidden_back_face_or_by_guessing():
    env = OfflineExplorationEnv()
    agent, _, feature = place_at_source(env)
    action = ExplorationTurn(choice=3, target_interactable_id=feature.feature_id)
    assert env.interactions.precheck(agent, action)
    env.visible_ids[agent].add(feature.feature_id)
    env.reset()
    assert env.interactions.precheck(agent, action) is None
    env.yaws[agent] += 180
    assert env.interactions.precheck(agent, action)
    env.yaws[agent] -= 180
    env.positions[agent] = tuple(feature.position[i] - feature.outward[i] * 200 for i in range(2))
    assert env.interactions.precheck(agent, action)


def test_inspection_is_partial_delayed_and_uses_public_aliases():
    env = OfflineExplorationEnv()
    agent, venue, feature = place_at_source(env)
    env.visible_ids[agent].add(feature.feature_id)
    env.reset()
    observations, rewards, done, info = env.step({agent: ExplorationTurn(choice=3, target_interactable_id=feature.feature_id,
                                                                      target_venue_id=env.interactions.aliases[venue.venue_id])})
    assert not observations[agent]["known_venue_evidence"] and rewards == {} and "scores" not in info
    observations, rewards, _, info = env.step({})
    assert set(env.revealed_facts[agent][venue.venue_id]) == {"accessible", "reachable"}
    assert info["actions"][agent]["result"] == "INSPECT_OK"
    public = json.dumps({k: v for k, v in observations[agent].items() if k != "ego_view"})
    assert venue.venue_id not in public
    assert env.interactions.aliases[venue.venue_id] in public


def test_memory_tool_is_free_private_and_cannot_validate_places():
    env = OfflineExplorationEnv()
    agent, other = env.agent_ids
    before = (env.step_index, dict(env.positions))
    result = env.remember_location(agent, {"name": "Imaginary Lobby", "description": "Behind a tower", "provenance": "reported", "source": "invented"})
    assert result["provenance"] == "hypothesis"
    assert (env.step_index, env.positions) == before
    assert not env.memory.notes[other]
    assert not env.memory.observed[agent]
    assert env.memory.notes[agent][result["location_id"]]["claim_verified"] is False


def test_reported_note_and_local_travel_are_allowed_without_seeing_destination():
    env = OfflineExplorationEnv()
    agent, other = env.agent_ids
    obs, _, _, _ = env.step({other: ExplorationTurn(choice=4, message="The Lobby is beyond the bookshop.")})
    message_id = obs[agent]["group_chat"][0]["message_id"]
    configure_corridor(env, agent)
    obs = env._build_observations()[agent]
    move = obs["local_moves"][0]
    action = ExplorationTurn(choice=5, target_affordance_id=move["affordance_id"], target_location_id="lobby_note",
                             memory_updates=[{"location_id": "lobby_note", "name": "Lobby", "description": "Beyond the bookshop",
                                              "provenance": "reported", "source": message_id}])
    before = env.step_index
    _, rewards, _, info = env.step({agent: action})
    assert env.step_index == before + 1 and rewards == {}
    assert info["actions"][agent]["result"] == "LOCAL_MOVE_OK"
    assert env.memory.notes[agent]["lobby_note"]["provenance"] == "reported"
    assert not env.memory.observed[agent]
    assert not env.memory.notes[other]


def configure_corridor(env, agent):
    nodes = (WalkNode("start", (0, 0), "intersection"), WalkNode("junction", (3000, 0), "intersection"),
             WalkNode("hidden", (3000, 3000), "intersection"))
    layout = DistrictLayout("test", walk_nodes=nodes,
                            walk_edges=(WalkEdge("start", "junction", 3000), WalkEdge("junction", "hidden", 3000)))
    env.scenario = replace(env.scenario, layout=layout)
    env.positions[agent], env.yaws[agent] = (0, 0), 0
    env._obstacles = []


def test_local_move_stops_at_junction_without_hidden_route_choice():
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    configure_corridor(env, agent)
    obs = env.reset()[agent]
    assert len(obs["local_moves"]) == 1
    result = env.step({agent: ExplorationTurn(choice=6, target_affordance_id=obs["local_moves"][0]["affordance_id"])})
    assert env.positions[agent] == (3000, 0)
    assert result[3]["actions"][agent]["planned_distance_cm"] <= 4000


def test_known_internal_venue_id_does_not_unlock_global_navigation():
    env = OfflineExplorationEnv()
    before = dict(env.positions)
    first, second = env.agent_ids
    _, _, _, info = env.step({first: ExplorationTurn(choice=5, target_venue_id=env.scenario.venues[0].venue_id),
                             second: ExplorationTurn(choice=5, target_venue_id="does_not_exist")})
    assert env.positions == before
    assert info["actions"][first]["reason"] == info["actions"][second]["reason"]


def test_busy_agents_do_not_accumulate_unseen_sensor_memory():
    env = OfflineExplorationEnv()
    agent, _, feature = place_at_source(env, "nameplate")
    env.scheduler.start(agent, ExplorationTurn(), 3)
    env.visible_ids[agent].add(feature.feature_id)
    env._build_observations()
    assert not env.memory.observed[agent]
    with pytest.raises(ValueError):
        env.remember_location(agent, {"name": "busy"})


def test_deadline_no_early_source_evidence():
    env = OfflineExplorationEnv(timing=TimingConfig(starts_at="17:59"))
    agent, _, feature = place_at_source(env, "meeting_area")
    env.visible_ids[agent].add(feature.feature_id)
    env.reset()
    env.step({agent: ExplorationTurn(choice=3, target_interactable_id=feature.feature_id)})
    obs, _, done, _ = env.step({})
    assert done and not obs[agent]["known_venue_evidence"]


def test_schema_extensions_do_not_change_legacy_schema():
    from benchmark.venue_meetup._core.action_space import VenueAgentTurn
    from benchmark.venue_meetup.exploration.prompt import build_exploration_prompt
    turn = ExplorationTurn.from_json({"choice": 6, "target_affordance_id": "path", "memory_updates": [{"name": "test"}]})
    assert turn.target_affordance_id == "path" and turn.memory_updates
    assert "memory_updates" not in VenueAgentTurn.to_json_schema()["schema"]["properties"]
    assert "memory_updates" in ExplorationTurn.to_json_schema()["schema"]["properties"]
    assert "ZERO" in build_exploration_prompt({})
    assert "90=north" in build_exploration_prompt({})


def test_public_compass_convention_matches_engine_heading():
    env = OfflineExplorationEnv()
    agent = env.agent_ids[0]
    for yaw, direction in [(0, "east"), (90, "north"), (180, "west"), (270, "south")]:
        env.yaws[agent] = yaw
        assert env._build_observations()[agent]["self_pose"]["facing"] == direction
