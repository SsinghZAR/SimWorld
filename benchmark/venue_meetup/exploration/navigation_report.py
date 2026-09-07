"""Post-run route-choice diagnostics; never agent feedback or reward shaping."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .corridors import direction_word


def summarize_navigation(trajectory):
    agents = defaultdict(lambda: {"decisions": 0, "no_options": 0, "one_option": 0,
                                  "multiple_options": 0, "multiple_directions": 0, "max_options": 0,
                                  "side_opening_choices": 0, "recovery_choices": 0,
                                  "successful_local_moves": 0, "blocked_local_moves": 0})
    for row in trajectory:
        for agent, turn in row.get("turns", {}).items():
            observation = row.get("observations", {}).get(agent, {})
            moves = observation.get("local_moves", [])
            count = len(moves)
            stats = agents[agent]
            stats["decisions"] += 1
            stats["no_options" if count == 0 else "one_option" if count == 1 else "multiple_options"] += 1
            stats["max_options"] = max(stats["max_options"], count)
            directions = {move.get("direction", direction_word(move.get("relative_angle_deg", 0))) for move in moves}
            stats["multiple_directions"] += len(directions) > 1
            if turn.get("choice") not in (5, 6):
                continue
            selected = next((move for move in moves if move["affordance_id"] == turn.get("target_affordance_id")), {})
            stats["side_opening_choices"] += selected.get("observation_basis") == "visible_street_opening"
            stats["recovery_choices"] += selected.get("observation_basis") == "visible_nearby_pavement"
            result = row.get("info", {}).get("actions", {}).get(agent, {}).get("result")
            stats["successful_local_moves"] += result == "LOCAL_MOVE_OK"
            stats["blocked_local_moves"] += result == "LOCAL_MOVE_BLOCKED"
    return {"evaluator_only": True, "agents": dict(agents),
            "note": "Counts describe only actual policy decisions, not busy ticks. No runtime scores or route recommendations are provided."}


def write_navigation_report(run_dir, trajectory):
    path = Path(run_dir) / "navigation_diagnostics.json"
    path.write_text(json.dumps(summarize_navigation(trajectory), indent=2) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    trajectory = json.loads((args.run_dir / "trajectory.json").read_text(encoding="utf-8"))
    print(write_navigation_report(args.run_dir, trajectory))


if __name__ == "__main__":
    main()
