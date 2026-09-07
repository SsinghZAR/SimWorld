"""Live junction choices/recovery diagnostics, separate from social evaluation."""

import argparse
import json
import math
from pathlib import Path

import cv2

from benchmark.venue_meetup.generator import generate_scenario
from benchmark.venue_meetup.varied_profiles import varied_profile
from simworld.communicator.communicator import Communicator
from simworld.communicator.unrealcv import UnrealCV

from .actions import ExplorationTurn
from .env import ExplorationEnv


def place(env, agent, position, yaw):
    """Evaluator-only pose setup. Never offered as an agent action."""
    state = env.get_agent_state(agent)
    env.communicator.unrealcv.set_location((*position, 150), state.actor_name)
    angle = math.radians(yaw)
    target = (position[0] + math.cos(angle) * 1000, position[1] + math.sin(angle) * 1000)
    env._face_point(state.actor_name, state.humanoid, target)
    env._settle_camera_after_turn()
    return env._build_observations()[agent]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/venue_meetup/junction_preflight"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scenario = varied_profile(generate_scenario(seed=7, template_id="rosebank_grid_3x3_v0", hidden_profile=True))
    env = ExplorationEnv(Communicator(UnrealCV(port=9000, ip="127.0.0.1", resolution=(640, 360))),
                         scenario, info_partition="spatial", navigate_mode="walk", speed=1000)
    checks = []
    try:
        env.reset()
        agent = env.agent_ids[0]
        junction = (-3800.0, 3800.0)
        for direction in ("ahead", "left", "right"):
            observation = place(env, agent, junction, 0)
            cv2.imwrite(str(args.output / f"junction_before_{direction}.png"), observation["ego_view"])
            directions = {move["direction"] for move in observation["local_moves"]}
            checks.append({"check": "junction_choices", "direction": direction,
                           "options": observation["local_moves"], "context": observation["local_route_context"],
                           "passed": {"ahead", "left", "right"} <= directions and "behind" not in directions})
            move = next((item for item in observation["local_moves"] if item["direction"] == direction), None)
            if move is None:
                continue
            intended = env.local_navigation.offered[agent][move["affordance_id"]].waypoints[-1]
            observations, _, _, info = env.step({agent: ExplorationTurn(choice=6, target_affordance_id=move["affordance_id"])})
            position = env._positions()[agent]
            cv2.imwrite(str(args.output / f"junction_after_{direction}.png"), observations[agent]["ego_view"])
            checks.append({"check": "selected_branch_walk", "direction": direction,
                           "result": info["actions"][agent], "position_internal": position,
                           "passed": info["actions"][agent]["result"] == "LOCAL_MOVE_OK"
                           and math.dist(position, intended) <= 300})
        observation = place(env, agent, (-1907.724, 5311.789), 270)
        cv2.imwrite(str(args.output / "recovery_before.png"), observation["ego_view"])
        move = next((item for item in observation["local_moves"] if item["kind"] == "rejoin visible pavement"), None)
        checks.append({"check": "off_route_recovery_available", "options": observation["local_moves"], "passed": move is not None})
        if move is not None:
            intended = env.local_navigation.offered[agent][move["affordance_id"]].waypoints[-1]
            observations, rewards, _, info = env.step({agent: ExplorationTurn(choice=6, target_affordance_id=move["affordance_id"])})
            position = env._positions()[agent]
            cv2.imwrite(str(args.output / "recovery_after.png"), observations[agent]["ego_view"])
            checks.append({"check": "recovery_walk", "result": info["actions"][agent],
                           "position_internal": position, "passed": info["actions"][agent]["result"] == "LOCAL_MOVE_OK"
                           and math.dist(position, intended) <= 300 and rewards == {}})
        report = {"diagnostic_only": True, "placement": "evaluator-only pose placements",
                  "passed": all(check["passed"] for check in checks), "checks": checks}
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for check in checks:
            print(check["check"], check.get("direction", ""), check["passed"], flush=True)
        return 0 if report["passed"] else 1
    finally:
        env.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
