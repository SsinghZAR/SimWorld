"""Evaluator-only live head-on physical passing check, not a social result."""

import argparse
import json
import math
from pathlib import Path

import cv2

from benchmark.venue_meetup.generator import generate_scenario
from benchmark.venue_meetup.varied_profiles import varied_profile
from simworld.communicator.communicator import Communicator
from simworld.communicator.unrealcv import UnrealCV

from .corridors import project
from .env import ExplorationEnv
from .junction_smoke import place


def follows_selected_move(start, waypoints, measured_path, clear):
    """Check the authorized connector plus segment, including bounded passing.

    The selected corridor alone may start after the pawn's authorized connector.
    A 150cm lateral passing envelope plus 25cm physical tolerance is allowed;
    longitudinal tolerance is only 25cm at the ends of each selected segment.
    Static clearance is checked on the actual measured path independently.
    """
    selected = (tuple(start),) + tuple(waypoints)
    segments = [(a, b) for a, b in zip(selected, selected[1:]) if math.dist(a, b) > 1e-6]
    def on_selected(p):
        for a, b in segments:
            length = math.dist(a, b)
            longitudinal = sum((p[i] - a[i]) * (b[i] - a[i]) for i in (0, 1)) / length
            if -25 <= longitudinal <= length + 25 and math.dist(p, project(p, a, b)) <= 175:
                return True
        return False
    return (bool(measured_path) and all(on_selected(p) for p in measured_path)
            and all(clear(a, b) for a, b in zip(measured_path, measured_path[1:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/venue_meetup/pedestrian_preflight'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scenario = varied_profile(generate_scenario(seed=7, template_id='rosebank_grid_3x3_v0', hidden_profile=True))
    env = ExplorationEnv(Communicator(UnrealCV(port=9000, ip='127.0.0.1', resolution=(640, 360))),
                         scenario, info_partition='spatial', navigate_mode='walk', speed=1000)
    settings_keys = ('speed', 'walk_waypoint_radius', 'min_step_duration', 'max_step_duration')
    checks = []
    try:
        env.reset()
        first, second = env.agent_ids
        place(env, first, (3475, 3800), 0)
        place(env, second, (3546, 3800), 180)
        # Both placements must settle before capturing/offering moves.
        env._settle_camera_after_turn()
        observations = env._build_observations()
        initial = env._positions()
        settings = {key: getattr(env, key) for key in settings_keys}
        progress = {agent: 0.0 for agent in env.agent_ids}
        for index in range(2):
            turns, selected = {}, {}
            for agent in env.agent_ids:
                obs = observations[agent]
                cv2.imwrite(str(args.output / f'{agent}_{index}_before.png'), obs['ego_view'])
                options = [m for m in obs['local_moves'] if m['direction'] == 'ahead']
                if not options:
                    continue
                move = min(options, key=lambda m: abs(m['relative_angle_deg']))
                selected[agent] = env.local_navigation.offered[agent][move['affordance_id']]
                turns[agent] = {'action': 'MOVE_LOCAL', 'target_affordance_id': move['affordance_id']}
            before = env._positions()
            observations, rewards, done, info = env.step(turns)
            after = env._positions()
            for agent, move in selected.items():
                result = info['actions'][agent]
                displacement = math.dist(before[agent], after[agent])
                progress[agent] += displacement
                path = info['movement_paths_internal'][agent]
                same_corridor = follows_selected_move(before[agent], move.waypoints, path, env.local_navigation.clear)
                restored = settings == {key: getattr(env, key) for key in settings_keys}
                checks.append({'agent': agent, 'action_index': index, 'selected_kind': move.kind,
                               'selected_stop_at': move.stop_at, 'result': result,
                               'before_internal': before[agent], 'after_internal': after[agent],
                               'selected_waypoints_internal': move.waypoints,
                               'path_validation': 'selected local polyline including initial connector; static clearance and bounded lateral deviation',
                               'displacement_cm': displacement, 'same_selected_corridor': same_corridor,
                               'settings_restored': restored,
                               'passed': result.get('moved_cm', 0) <= 4000 and same_corridor and restored and rewards == {}})
                cv2.imwrite(str(args.output / f'{agent}_{index}_after.png'), observations[agent]['ego_view'])
            if done or all(distance >= 200 for distance in progress.values()):
                break
        passed = bool(checks) and all(c['passed'] for c in checks) and all(d >= 200 for d in progress.values())
        report = {'diagnostic_only': True, 'placement': 'evaluator-only initial pose placements; actions use physical walking',
                  'initial_positions_internal': initial, 'final_positions_internal': env._positions(),
                  'progress_cm': progress, 'passed': passed, 'checks': checks}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'passed': passed, 'progress_cm': progress}), flush=True)
        return 0 if passed else 1
    finally:
        env.disconnect()


if __name__ == '__main__':
    raise SystemExit(main())
