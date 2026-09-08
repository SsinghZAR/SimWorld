"""Natural frontage approach diagnostic with evaluator-selected initial street poses."""

import argparse
import json
import math
from pathlib import Path

import cv2

from benchmark.venue_meetup.coarse_map import render_coarse_map
from benchmark.venue_meetup.generator import generate_scenario
from benchmark.venue_meetup.preview_runtime import (
    capture_hidden_camera,
    spawn_hidden_camera,
)
from benchmark.venue_meetup.varied_profiles import varied_profile
from simworld.communicator.communicator import Communicator
from simworld.communicator.unrealcv import UnrealCV

from .corridors import project, relative_angle
from .env import ExplorationEnv
from .junction_smoke import place
from .layout_variant import TEMPLATE_ID
from .movement import handle


def street_start(layout, frontage):
    """Adjacent authored street, 30m along pavement from frontage projection."""
    street = min(layout.streets, key=lambda s: math.dist(frontage[:2], project(frontage, s.start, s.end)))
    anchor = project(frontage, street.start, street.end)
    length = math.dist(street.start, street.end)
    unit = tuple((street.end[i] - street.start[i]) / length for i in (0, 1))
    candidates = [tuple(anchor[i] + sign * unit[i] * 3000 for i in (0, 1)) for sign in (-1, 1)]
    return min(candidates, key=lambda p: math.dist(p, project(p, street.start, street.end)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template-id', default=TEMPLATE_ID)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output', type=Path, default=Path('runs/venue_meetup/frontage_preflight'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scenario = varied_profile(generate_scenario(seed=args.seed, template_id=args.template_id, hidden_profile=True))
    env = ExplorationEnv(Communicator(UnrealCV(port=9000, ip='127.0.0.1', resolution=(640, 360))),
                         scenario, info_partition='spatial', navigate_mode='walk', speed=1000)
    reports = []
    try:
        for venue in scenario.venues:
            observations = env.reset()  # Full fresh episode clock and private memory per venue.
            agent = next(a.agent_id for a in scenario.agents if a.zone_id == venue.zone_id)
            prefix = args.output / venue.venue_id
            for ident, observation in observations.items():
                cv2.imwrite(str(prefix) + f'_initial_{ident}.png', observation['ego_view'])
            features = {f.kind: f for f in env.interactions.features.values() if f.venue_id == venue.venue_id}
            entrance = features['entrance']
            start = street_start(scenario.layout, entrance.position)
            yaw = math.degrees(math.atan2(entrance.position[1] - start[1], entrance.position[0] - start[0]))
            place(env, agent, start, yaw)
            observations = env._build_observations()
            report = {'venue_internal': venue.venue_id, 'agent': agent,
                      'street_start_internal': env._positions()[agent], 'actions': [], 'sources': {},
                      'first_source_tick': None, 'entrance_seen': False, 'nameplate_seen': False}
            report.update(entrance_approach_attempted=False, entrance_approach_succeeded=False)

            def record():
                obs = observations[agent]
                ids = {f['feature_id'] for f in obs['visible_features']}
                report['entrance_seen'] |= entrance.feature_id in ids
                report['nameplate_seen'] |= features['nameplate'].feature_id in ids
                if obs['nearby_interactables'] and report['first_source_tick'] is None:
                    report['first_source_tick'] = env.step_index
                cv2.imwrite(str(prefix) + f'_tick_{env.step_index}.png', obs['ego_view'])

            def step(action):
                nonlocal observations
                before = observations[agent]
                visible_before = before['visible_features']
                moves_before = before['local_moves']
                observations, rewards, done, info = env.step({agent: action} if agent in env.ready_agent_ids else {})
                report['actions'].append({'tick': env.step_index, 'submitted': action,
                                          'visible_features_before': visible_before, 'local_moves_before': moves_before,
                                          'result': info['actions'].get(agent), 'empty_rewards': rewards == {}})
                record()
                return done

            def face(target):
                position = env._positions()[agent]
                yaw_now = env.get_kinematic_state(agent)['yaw_deg']
                angle = relative_angle(position, yaw_now, target)
                if abs(angle) > 1 and not env.terminated:
                    step({'action': 'LOOK', 'angle': min(180, abs(angle)), 'clockwise': angle < 0})

            record()
            # LOOK headings are evaluator reference geometry; every movement
            # target below must first exist in the agent's current visible menu.
            for _ in range(6):
                if env.terminated:
                    break
                visible = {f['feature_id']: f for f in observations[agent]['visible_features']}
                chosen = next((f for f in (entrance, features['nameplate']) if f.feature_id in visible), None)
                if chosen:
                    ident = handle('approach_', chosen.feature_id)
                    move = next((m for m in observations[agent]['local_moves'] if m['affordance_id'] == ident), None)
                    if move:
                        report['entrance_approach_attempted'] = True
                        report['approach_feature_kind'] = chosen.kind
                        step({'action': 'MOVE_LOCAL', 'target_affordance_id': ident})
                        report['entrance_approach_succeeded'] = env.last_actions_internal.get(agent, {}).get('result') == 'LOCAL_MOVE_OK'
                        break
                step({'action': 'LOOK', 'angle': 45, 'clockwise': True})
            face(features['nameplate'].position)
            for kind in ('hours', 'access', 'services', 'meeting_area'):
                if env.terminated:
                    report['sources'][kind] = {'passed': False, 'reason': 'episode ended'}
                    continue
                feature = features[kind]
                face(feature.position)
                source = next((s for s in observations[agent]['nearby_interactables'] if s['interaction_id'] == feature.feature_id), None)
                if source is None:
                    report['sources'][kind] = {'passed': False, 'reason': 'source not visible from physical approach', 'tick': env.step_index}
                    continue
                # Optional finer movement still uses only an offered handle.
                ident = handle('approach_', source['interaction_id'])
                if any(m['affordance_id'] == ident for m in observations[agent]['local_moves']):
                    step({'action': 'MOVE_LOCAL', 'target_affordance_id': ident})
                    face(feature.position)
                if env.terminated:
                    report['sources'][kind] = {'passed': False, 'reason': 'episode ended'}
                    continue
                step({'action': 'INSPECT', 'target_interactable_id': source['interaction_id']})
                while agent not in env.ready_agent_ids and not env.terminated:
                    step({})
                result = env.last_actions_internal.get(agent, {})
                report['sources'][kind] = {'passed': result.get('result') == 'INSPECT_OK',
                                            'tick': env.step_index, 'result': env._public_result(result)}
            marker = features['meeting_point']
            report.update(rendezvous_marker_seen=False, marker_approach_succeeded=False, inside_region=False)
            report['marker_start_position_internal'] = env._positions()[agent]
            report['marker_start_inside_region'] = venue.region.contains(env._positions()[agent])
            if not env.terminated:
                face(marker.position)
                seen = any(f['feature_id'] == marker.feature_id for f in observations[agent]['visible_features'])
                report['rendezvous_marker_seen'] = seen
                ident = handle('approach_', marker.feature_id)
                if seen and any(m['affordance_id'] == ident for m in observations[agent]['local_moves']):
                    step({'action': 'MOVE_LOCAL', 'target_affordance_id': ident})
                    report['marker_approach_succeeded'] = env.last_actions_internal.get(agent, {}).get('result') == 'LOCAL_MOVE_OK'
                else:
                    report['marker_failure_reason'] = 'Ground marker or current approach handle unavailable.'
                report['inside_region'] = venue.region.contains(env._positions()[agent])
                if not report['marker_approach_succeeded'] or not report['inside_region']:
                    report.setdefault('marker_failure_reason', 'Physical marker approach did not finish inside the meeting region.')
            else:
                report['marker_failure_reason'] = 'Episode ended before ground marker check.'
            report['passed'] = (report['entrance_seen'] and report['nameplate_seen']
                                and report['rendezvous_marker_seen'] and report['marker_approach_succeeded'] and report['inside_region']
                                and not report['marker_start_inside_region']
                                and report['entrance_approach_attempted'] and report['entrance_approach_succeeded']
                                and all(s['passed'] for s in report['sources'].values())
                                and len(report['sources']) == 4 and all(a['empty_rewards'] for a in report['actions']))
            reports.append(report)
            # Persist each completed case so a subsequent physical failure does
            # not lose prior evidence. This file remains evaluator-only.
            (args.output / 'report.json').write_text(json.dumps({'diagnostic_only': True, 'passed': False, 'venues': reports}, indent=2), encoding='utf-8')
        render_coarse_map(scenario, args.output / 'coarse_map.png')
        # Spawn survey camera only after every policy-camera diagnostic is done.
        camera = spawn_hidden_camera(env.communicator, position=(0, 0, 30000), direction=(1, 0), resolution=(640, 360))
        capture_hidden_camera(env.communicator, camera, position=(0, 0, 30000), yaw_deg=0,
                              actor_pitch_deg=-89, direct_camera_pitch_deg=-90, fov_deg=90, frame_gamma=1,
                              output_path=args.output / 'top_down.png', mask_path=args.output / 'top_down_mask.png')
        passed = len(reports) == len(scenario.venues) and all(r['passed'] for r in reports)
        (args.output / 'report.json').write_text(json.dumps({'diagnostic_only': True,
            'placement': 'one evaluator-selected adjacent street pose per venue; physical paid actions thereafter; evaluator reference LOOK headings',
            'passed': passed, 'venues': reports}, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'passed': passed, 'venues': len(reports)}), flush=True)
        return 0 if passed else 1
    finally:
        env.disconnect()


if __name__ == '__main__':
    raise SystemExit(main())
