"""Live diagnostic placements and local movement; never a social success claim."""

import argparse
import json
from pathlib import Path

import cv2

from benchmark.venue_meetup.generator import generate_scenario
from benchmark.venue_meetup.varied_profiles import varied_profile
from simworld.communicator.communicator import Communicator
from simworld.communicator.unrealcv import UnrealCV

from .actions import ExplorationTurn
from .env import ExplorationEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-size", type=int, choices=(3, 5, 7), default=3)
    parser.add_argument("--output", type=Path, default=Path("runs/venue_meetup/exploration_preflight"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scenario = varied_profile(generate_scenario(seed=7, template_id=f"rosebank_grid_{args.grid_size}x{args.grid_size}_v0", hidden_profile=True))
    env = ExplorationEnv(Communicator(UnrealCV(port=9000, ip="127.0.0.1", resolution=(640, 360))),
                         scenario, info_partition="spatial", navigate_mode="walk", speed=1000)
    checks = []
    try:
        observations = env.reset()
        for agent, obs in observations.items():
            cv2.imwrite(str(args.output / f"initial_{agent}.png"), obs["ego_view"])
            serialized = json.dumps({k: v for k, v in obs.items() if k != "ego_view"})
            checks.append({"check": "no_canonical_ids", "agent": agent,
                           "passed": all(venue.venue_id not in serialized for venue in scenario.venues)})
        turns = {agent: ExplorationTurn(choice=6, target_affordance_id=obs["local_moves"][0]["affordance_id"])
                 if obs["local_moves"] else ExplorationTurn(choice=2, angle=90, clockwise=True)
                 for agent, obs in observations.items()}
        _, _, _, info = env.step(turns)
        for agent, result in info["actions"].items():
            checks.append({"check": "initial_local_move", "agent": agent, "result": result,
                           "passed": result["result"] == "LOCAL_MOVE_OK"})
        receiver, sender = env.agent_ids
        observations, _, _, _ = env.step({sender: ExplorationTurn(choice=4, message="There may be a courtyard beyond the bookshop.")})
        message_id = observations[receiver]["group_chat"][-1]["message_id"]
        tick = env.step_index
        saved = env.remember_location(receiver, {"location_id": "reported_courtyard", "name": "Reported courtyard",
                                                "description": "Beyond the bookshop; not personally verified.",
                                                "provenance": "reported", "source": message_id})
        checks.append({"check": "free_private_reported_memory", "agent": receiver,
                       "passed": env.step_index == tick and saved["provenance"] == "reported"
                       and not env.memory.notes[sender]})
        moves = observations[receiver]["local_moves"]
        look_actions = 0
        while not moves and look_actions < 4:
            observations, _, _, _ = env.step({receiver: ExplorationTurn(choice=2, angle=90, clockwise=True)})
            look_actions += 1
            moves = observations[receiver]["local_moves"]
        tick = env.step_index
        if moves:
            cv2.imwrite(str(args.output / "reported_location_travel_view.png"), observations[receiver]["ego_view"])
            _, _, _, result_info = env.step({receiver: ExplorationTurn(choice=5, target_location_id="reported_courtyard",
                                                                     target_affordance_id=moves[0]["affordance_id"])})
            result = result_info["actions"][receiver]
            checks.append({"check": "local_travel_toward_report", "agent": receiver, "result": result,
                           "paid_look_actions_before_travel": look_actions,
                           "passed": result["result"] == "LOCAL_MOVE_OK" and env.step_index == tick + 1})
        else:
            checks.append({"check": "local_travel_toward_report", "passed": False, "reason": "No local movement available at smoke pose."})
        for venue in scenario.venues:
            agent = next(spec.agent_id for spec in scenario.agents if spec.zone_id == venue.zone_id)
            env._teleport_navigate(agent, venue)  # Explicit evaluator-only placement.
            obs = env._build_observations()[agent]
            cv2.imwrite(str(args.output / f"front_{venue.venue_id}.png"), obs["ego_view"])
            kinds = {feature["kind"] for feature in obs["visible_features"] if feature.get("venue_id") == env.interactions.aliases[venue.venue_id]}
            checks.append({"check": "separate_nameplate_and_entrance", "venue": venue.venue_id,
                           "visible_kinds": sorted(kinds), "passed": {"nameplate", "entrance"} <= kinds})
            for point in env.interactions.points.values():
                if point.venue_id != venue.venue_id:
                    continue
                feature = env.interactions.features[point.interaction_id]
                position = tuple(feature.position[i] + feature.outward[i] * 450 for i in range(2))
                state = env.get_agent_state(agent)
                env.communicator.unrealcv.set_location((*position, 150), state.actor_name)
                # Diagnostic teleports need the pawn/camera to settle after a
                # large displacement; physical model travel has no such jump.
                env._settle()
                env._face_point(state.actor_name, state.humanoid, feature.position[:2])
                env._settle_camera_after_turn()
                source_obs = env._build_observations()[agent]
                cv2.imwrite(str(args.output / f"source_{venue.venue_id}_{point.kind.key}.png"), source_obs["ego_view"])
                result = env.interactions.inspect(agent, ExplorationTurn(choice=3, target_interactable_id=point.interaction_id))
                checks.append({"check": "source", "venue": venue.venue_id, "kind": point.kind.key,
                               "visible_at_capture": any(source["interaction_id"] == point.interaction_id for source in source_obs["nearby_interactables"]),
                               "result": result, "passed": result["result"] == "INSPECT_OK"})
            env.execute_action(agent, ExplorationTurn(choice=2, angle=180, clockwise=True))
            hidden = env._build_observations()[agent]
            cv2.imwrite(str(args.output / f"turned_away_{venue.venue_id}.png"), hidden["ego_view"])
            checks.append({"check": "turn_away_hides_sources", "venue": venue.venue_id,
                           "passed": not any(source["venue_id"] == env.interactions.aliases[venue.venue_id] for source in hidden["nearby_interactables"])})
        report = {"diagnostic_only": True, "placement": "includes evaluator-only teleport placements",
                  "passed": all(check["passed"] for check in checks), "checks": checks}
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for check in checks:
            print(check["check"], check.get("venue", check.get("agent", "")), check.get("kind", ""), check["passed"], flush=True)
        return 0 if report["passed"] else 1
    finally:
        env.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
