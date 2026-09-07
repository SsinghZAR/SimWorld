"""Observation-only exploration smoke, not an informed solvability oracle."""

from collections import defaultdict

from .actions import ExplorationTurn


class ExplorationSmokePolicy:
    def __init__(self):
        self.visits = defaultdict(lambda: defaultdict(int))

    def act_all(self, observations, **kwargs):
        turns = {}
        for agent, obs in observations.items():
            updates = [{"name": feature["label"], "description": "Seen in my current view.",
                        "provenance": "observed", "source": feature["feature_id"]}
                       for feature in obs["visible_features"] if feature["kind"] == "nameplate"]
            source = next((source for source in obs["nearby_interactables"]
                           if source["permitted"] and not source["checked"]), None)
            if obs["step"] == 0:
                turn = ExplorationTurn(choice=4, message=obs["private_constraint"])
            elif source:
                turn = ExplorationTurn(choice=3, target_interactable_id=source["interaction_id"])
            elif obs["local_moves"]:
                options = obs["local_moves"]
                selected = min(options, key=lambda move: (self.visits[agent][move["affordance_id"]], abs(move["relative_angle_deg"])))
                self.visits[agent][selected["affordance_id"]] += 1
                turn = ExplorationTurn(choice=6, target_affordance_id=selected["affordance_id"])
            else:
                turn = ExplorationTurn(choice=2, angle=90, clockwise=True)
            turn.memory_updates = updates[:8]
            turns[agent] = turn
        return turns, [{"agent_id": agent, "baseline": "local_exploration_smoke_not_solvability_oracle",
                        "parsed_turn": turn.compact()} for agent, turn in turns.items()]
