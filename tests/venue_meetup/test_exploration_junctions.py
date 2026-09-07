"""Meaningful local choices, occlusion and off-corridor recovery controls."""

import math
from dataclasses import replace

import pytest

from benchmark.venue_meetup.exploration.actions import ExplorationTurn
from benchmark.venue_meetup.exploration.corridors import CorridorGeometry
from benchmark.venue_meetup.layout import (
    DistrictLayout,
    StreetSegment,
    WalkEdge,
    WalkNode,
)
from benchmark.venue_meetup.navigation import Obstacle, building_obstacles
from tests.venue_meetup.test_exploration import OfflineExplorationEnv


def cross_env(position=(0, 0), yaw=0):
    env = OfflineExplorationEnv()
    nodes = [WalkNode("centre", (0, 0), "intersection")]
    points = {"east": (4000, 0), "north": (0, 4000), "west": (-4000, 0), "south": (0, -4000)}
    nodes.extend(WalkNode(name, point, "sidewalk") for name, point in points.items())
    layout = DistrictLayout("cross", walk_nodes=tuple(nodes),
                            streets=(StreetSegment("horizontal", (-4000, 0), (4000, 0), 1200, 200),
                                     StreetSegment("vertical", (0, -4000), (0, 4000), 1200, 200)),
                            walk_edges=tuple(WalkEdge("centre", name, 4000) for name in points))
    env.scenario = replace(env.scenario, layout=layout)
    env._obstacles = []
    env.positions[env.agent_ids[0]], env.yaws[env.agent_ids[0]] = position, yaw
    return env


@pytest.mark.parametrize("yaw", (0, 90, 180, 270))
def test_crossroads_offer_ahead_and_both_visible_side_openings(yaw):
    env = cross_env(yaw=yaw)
    obs = env.reset()[env.agent_ids[0]]
    assert {move["direction"] for move in obs["local_moves"]} == {"ahead", "left", "right"}
    assert obs["local_route_context"]["junction_visible"]
    assert obs["local_navigation_version"] == "junction_openings_v2"
    assert not any(move["direction"] == "behind" for move in obs["local_moves"])
    for move in obs["local_moves"]:
        if move["direction"] != "ahead":
            assert move["observation_basis"] == "visible_street_opening"
            assert move["distance_m"] <= 5


@pytest.mark.parametrize("direction,expected", [("left", (0, 500)), ("right", (0, -500)), ("ahead", (4000, 0))])
def test_agent_selected_branches_produce_different_physical_endpoints(direction, expected):
    env = cross_env()
    agent = env.agent_ids[0]
    obs = env.reset()[agent]
    move = next(item for item in obs["local_moves"] if item["direction"] == direction)
    _, rewards, _, info = env.step({agent: ExplorationTurn(choice=6, target_affordance_id=move["affordance_id"])})
    assert env.positions[agent] == expected
    assert rewards == {} and info["actions"][agent]["duration_ticks"] == 1


def test_wall_hides_side_path_without_revealing_alternative_route():
    env = cross_env()
    env._obstacles = [Obstacle(0, 600, 220)]
    obs = env.reset()[env.agent_ids[0]]
    assert "left" not in {item["direction"] for item in obs["local_moves"]}
    assert "ahead" in {item["direction"] for item in obs["local_moves"]}


def test_distant_crossroad_does_not_expose_its_branches():
    env = cross_env(position=(-2500, 0))
    obs = env.reset()[env.agent_ids[0]]
    assert not obs["local_route_context"]["junction_visible"]
    assert not any(item["observation_basis"] == "visible_street_opening" for item in obs["local_moves"])


def test_visible_bend_is_available_without_a_dead_end_menu():
    env = cross_env()
    layout = env.scenario.layout
    env.scenario = replace(env.scenario, layout=replace(layout, walk_edges=tuple(edge for edge in layout.walk_edges if edge.end_node_id in ("west", "north"))))
    obs = env.reset()[env.agent_ids[0]]
    assert [item["direction"] for item in obs["local_moves"]] == ["left"]
    assert obs["local_route_context"]["junction_visible"]


def test_off_corridor_agent_can_rejoin_visible_pavement_without_an_onward_route():
    env = cross_env(position=(-1500, 1500), yaw=270)
    agent = env.agent_ids[0]
    obs = env.reset()[agent]
    recover = next(item for item in obs["local_moves"] if item["kind"] == "rejoin visible pavement")
    assert recover["distance_m"] == 15
    _, _, _, info = env.step({agent: ExplorationTurn(choice=6, target_affordance_id=recover["affordance_id"])})
    assert env.positions[agent] == (-1500, 0)
    assert info["actions"][agent]["duration_ticks"] == 1


def test_recovery_does_not_go_through_walls_or_extend_beyond_local_range():
    env = cross_env(position=(-1500, 1500), yaw=270)
    env._obstacles = [Obstacle(-1500, 750, 400)]
    obs = env.reset()[env.agent_ids[0]]
    assert not any(item["kind"] == "rejoin visible pavement" for item in obs["local_moves"])
    env = cross_env(position=(-7000, 7000), yaw=270)
    assert not env.reset()[env.agent_ids[0]]["local_moves"]


def test_turning_invalidates_old_view_handles():
    env = cross_env()
    agent = env.agent_ids[0]
    move = env.reset()[agent]["local_moves"][0]
    env.yaws[agent] += 90
    assert env.local_navigation.resolve(agent, move["affordance_id"]) is None


def test_short_branch_entry_does_not_offer_an_already_reached_destination():
    env = cross_env(position=(0, 350), yaw=0)
    agent = env.agent_ids[0]
    env.reset()
    for move in env.local_navigation.offered[agent].values():
        assert math.dist(env.positions[agent], move.waypoints[-1]) > env.walk_waypoint_radius


def test_redundant_midpoints_are_removed_but_real_corners_remain():
    layout = DistrictLayout("line", walk_nodes=(WalkNode("a", (0, 0), "sidewalk"), WalkNode("b", (4000, 0), "sidewalk")),
                            walk_edges=(WalkEdge("a", "b", 4000, waypoints=((2000, 0),)),))
    geometry = CorridorGeometry(layout)
    assert len(geometry.segments) == 1
    bent = replace(layout, walk_edges=(WalkEdge("a", "b", 5000, waypoints=((2000, 1000),)),))
    assert len(CorridorGeometry(bent).segments) == 2


@pytest.mark.parametrize("position", [(3796.583, 3800), (-3794.897, 3800)])
def test_recorded_rosebank_junctions_now_offer_multiple_choices(position):
    env = OfflineExplorationEnv()
    env._obstacles = building_obstacles(env.scenario, clearance=env.walk_clearance, landmark_radius=env.walk_landmark_radius)
    agent = env.agent_ids[0]
    env.positions[agent] = position
    env.yaws[agent] = 0
    options = env.reset()[agent]["local_moves"]
    assert {item["direction"] for item in options} >= {"ahead", "left", "right"}


def test_recorded_off_route_pose_can_recover_after_looking_at_the_road():
    env = OfflineExplorationEnv()
    env._obstacles = building_obstacles(env.scenario, clearance=env.walk_clearance, landmark_radius=env.walk_landmark_radius)
    agent = env.agent_ids[0]
    env.positions[agent] = (-1907.724, 5311.789)
    env.yaws[agent] = 270
    options = env.reset()[agent]["local_moves"]
    recover = next(item for item in options if item["kind"] == "rejoin visible pavement")
    env.step({agent: ExplorationTurn(choice=6, target_affordance_id=recover["affordance_id"])})
    assert math.isclose(env.positions[agent][1], 3800)
