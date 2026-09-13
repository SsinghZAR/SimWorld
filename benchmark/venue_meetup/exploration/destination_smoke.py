"""Physical known-destination return/sharing diagnostic; no model or social oracle."""

import argparse
import json
import math
from pathlib import Path

import cv2

from benchmark.venue_meetup.generator import generate_scenario
from benchmark.venue_meetup.varied_profiles import varied_profile
from simworld.communicator.communicator import Communicator
from simworld.communicator.unrealcv import UnrealCV

from .env import ExplorationEnv
from .junction_smoke import place
from .layout_variant import TEMPLATE_ID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template-id', default=TEMPLATE_ID)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--venue-index', type=int, default=0)
    parser.add_argument('--all-venues', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('runs/venue_meetup/known_destination_preflight'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scenario = varied_profile(generate_scenario(seed=args.seed, template_id=args.template_id, hidden_profile=True))
    indices = range(len(scenario.venues)) if args.all_venues else [args.venue_index]
    if any(index < 0 or index >= len(scenario.venues) for index in indices):
        parser.error('venue-index outside this diagnostic scenario')
    env = ExplorationEnv(Communicator(UnrealCV(port=9000, ip='127.0.0.1', resolution=(640, 360))),
                         scenario, info_partition='spatial', navigate_mode='walk', speed=1000)
    cases = []
    def persist():
        report = {'diagnostic_only': True, 'passed': bool(cases) and all(c['passed'] for c in cases), 'cases': cases}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        return report

    def finish_case(case):
        persist()
        print(json.dumps({'venue': case['venue_internal'], 'passed': case['passed'],
                          'failure': case.get('failure'), 'tick': env.step_index}), flush=True)

    try:
        for index in indices:
            observations = env.reset()
            venue = scenario.venues[index]
            owner = next(a.agent_id for a in scenario.agents if a.zone_id == venue.zone_id)
            recipient = next(a.agent_id for a in scenario.agents if a.agent_id != owner)
            gateway = tuple(env._positions()[recipient])
            feature = next(f for f in env.interactions.features.values() if f.venue_id == venue.venue_id and f.kind == 'nameplate')
            start = tuple(feature.position[i] + feature.outward[i] * 500 for i in (0, 1))
            yaw = math.degrees(math.atan2(-feature.outward[1], -feature.outward[0]))
            place(env, owner, start, yaw)  # One explicit evaluator-only discovery pose.
            observations = env._build_observations()
            case = {'venue_internal': venue.venue_id, 'owner': owner, 'recipient': recipient,
                    'placement': 'evaluator-only initial nameplate pose for owner; recipient remains at gateway',
                    'ticks': [], 'journeys': [], 'passed': False}
            cases.append(case)

            def step(turns):
                nonlocal observations
                observations, rewards, done, info = env.step(turns)
                case['ticks'].append({'tick': env.step_index, 'actions': info['actions'],
                                      'paths_internal': info['movement_paths_internal'], 'empty_rewards': rewards == {}})
                persist()
                for agent in env.agent_ids:
                    cv2.imwrite(str(args.output / f'venue_{index}_{agent}_tick_{env.step_index}.png'), observations[agent]['ego_view'])
                return info

            destination = next((d for d in observations[owner]['memory']['known_destinations']
                                if d['source'] == feature.feature_id), None)
            if destination is None:
                case['failure'] = 'Nameplate did not identify a grounded destination from the diagnostic pose.'
                finish_case(case)
                continue
            local = None
            for _ in range(4):
                options = [m for m in observations[owner]['local_moves'] if not m['kind'].startswith('approach ') and m['distance_m'] >= 10]
                if options:
                    local = max(options, key=lambda m: m['distance_m'])
                    break
                step({owner: {'action': 'LOOK', 'angle': 90, 'clockwise': True}})
            if local is None:
                case['failure'] = 'No currently visible local move for the return test.'
                finish_case(case)
                continue
            info = step({owner: {'action': 'MOVE_LOCAL', 'target_affordance_id': local['affordance_id']}})
            case['local_move_result'] = info['actions'][owner]
            case['local_pose_internal'] = env._positions()[owner]
            case['owner_return_start_outside'] = not venue.region.contains(env._positions()[owner])
            if not case['owner_return_start_outside']:
                case['failure'] = 'Local move did not leave the meeting region; return would be a no-op.'
                finish_case(case)
                continue

            def navigate(agent):
                before_tick, before_position = env.step_index, env._positions()[agent]
                available = next(d for d in observations[agent]['memory']['known_destinations']
                                 if d['location_id'] == destination['location_id'])
                estimated = available.get('estimated_duration_ticks')
                info = step({agent: {'action': 'NAVIGATE', 'target_location_id': destination['location_id']}})
                while agent not in env.ready_agent_ids and not env.terminated:
                    info = step({})
                result = info['actions'].get(agent, {})
                case['journeys'].append({'agent': agent, 'start_internal': before_position,
                                         'end_internal': env._positions()[agent], 'estimated_ticks': estimated,
                                         'elapsed_ticks': env.step_index - before_tick, 'result': result,
                                         'passed': result.get('result') == 'NAVIGATE_OK' and venue.region.contains(env._positions()[agent])
                                         and result.get('moved_cm', 0) > 0
                                         and env.step_index - before_tick == estimated})

            navigate(owner)
            if env.terminated:
                case['failure'] = 'Episode ended before communication.'
                finish_case(case)
                continue
            case['recipient_before_share'] = observations[recipient]['memory']['known_destinations']
            if any(d['location_id'] == destination['location_id'] for d in case['recipient_before_share']):
                case['failure'] = 'Recipient already knew this destination before sharing.'
                finish_case(case)
                continue
            step({owner: {'action': 'COMMUNICATE', 'message': f"Destination reference: {destination['name']}."}})
            case['recipient_after_share'] = observations[recipient]['memory']['known_destinations']
            case['recipient_gateway_unchanged'] = tuple(env._positions()[recipient]) == gateway
            if not any(d['location_id'] == destination['location_id'] and d['provenance'] == 'reported'
                       for d in case['recipient_after_share']):
                case['failure'] = 'Delivered grounded name did not transfer its route reference.'
                finish_case(case)
                continue
            navigate(recipient)
            case['no_evidence_leak'] = all(not observations[a]['known_venue_evidence'] for a in env.agent_ids)
            case['passed'] = (len(case['journeys']) == 2 and all(j['passed'] for j in case['journeys'])
                              and case['local_move_result']['result'] == 'LOCAL_MOVE_OK'
                              and case['recipient_gateway_unchanged'] and case['no_evidence_leak']
                              and all(t['empty_rewards'] for t in case['ticks']))
            finish_case(case)
        report = persist()
        print(json.dumps({'passed': report['passed'], 'cases': len(cases)}), flush=True)
        return 0 if report['passed'] else 1
    finally:
        env.disconnect()


if __name__ == '__main__':
    raise SystemExit(main())
