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
                                  "successful_local_moves": 0, "blocked_local_moves": 0,
                                  'total_actions': 0, 'completed_actions': 0, 'failed_actions': 0,
                                  'blocked_actions': 0, 'waits': 0, 'communications': 0,
                                  'first_entrance_tick': None, 'first_nameplate_tick': None,
                                  'first_source_tick': None, 'first_successful_inspection_tick': None,
                                  'distinct_named_venues': 0})
    named = defaultdict(set)
    completions = set()
    for row_index, row in enumerate(trajectory):
        for agent, observation in row.get('observations', {}).items():
            # The runner logs all camera states but submits only ready-agent
            # observations to the policy. Busy frames cannot establish discovery.
            if agent not in row.get('turns', {}) or observation.get('own_activity', {}).get('status', 'ready') != 'ready':
                continue
            stats = agents[agent]
            tick = observation.get('step', row.get('step', row_index))
            for feature in observation.get('visible_features', []):
                kind = feature.get('kind')
                key = ('first_entrance_tick' if kind == 'entrance' else 'first_nameplate_tick'
                       if kind == 'nameplate' else 'first_source_tick' if kind in
                       ('hours', 'access', 'services', 'meeting_area') else None)
                if key and stats[key] is None:
                    stats[key] = tick
                if kind == 'nameplate':
                    named[agent].add(feature.get('venue_id', feature.get('feature_id')))
            stats['distinct_named_venues'] = len(named[agent])
        for agent, result in row.get('info', {}).get('actions', {}).items():
            tick = result.get('completed_tick', row.get('info', {}).get('step', row.get('step', row_index)))
            key = (agent, tick)
            if key in completions:
                continue
            completions.add(key)
            stats = agents[agent]
            outcome = result.get('result', '')
            stats['completed_actions'] += 1
            stats['failed_actions'] += outcome.endswith('_FAILED')
            stats['blocked_actions'] += 'BLOCKED' in outcome
            stats['successful_local_moves'] += outcome == 'LOCAL_MOVE_OK'
            stats['blocked_local_moves'] += outcome == 'LOCAL_MOVE_BLOCKED'
            if outcome == 'INSPECT_OK' and stats['first_successful_inspection_tick'] is None:
                stats['first_successful_inspection_tick'] = tick
        for agent, turn in row.get("turns", {}).items():
            observation = row.get("observations", {}).get(agent, {})
            moves = observation.get("local_moves", [])
            count = len(moves)
            stats = agents[agent]
            stats["decisions"] += 1
            stats['total_actions'] += 1
            stats['waits'] += turn.get('choice') == 0 or turn.get('action') == 'WAIT'
            stats['communications'] += turn.get('choice') == 4 or turn.get('action') == 'COMMUNICATE'
            stats["no_options" if count == 0 else "one_option" if count == 1 else "multiple_options"] += 1
            stats["max_options"] = max(stats["max_options"], count)
            directions = {move.get("direction", direction_word(move.get("relative_angle_deg", 0))) for move in moves}
            stats["multiple_directions"] += len(directions) > 1
            if turn.get("choice") not in (5, 6):
                continue
            selected = next((move for move in moves if move["affordance_id"] == turn.get("target_affordance_id")), {})
            stats["side_opening_choices"] += selected.get("observation_basis") == "visible_street_opening"
            stats["recovery_choices"] += selected.get("observation_basis") == "visible_nearby_pavement"
    return {"evaluator_only": True, "agents": dict(agents),
            "note": "Decision counts exclude busy ticks; completion counts include actions finishing while busy. No runtime scores or route recommendations are provided."}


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
