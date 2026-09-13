"""Private factual action receipts; never a route planner or model summary."""

import json
from collections import Counter, deque
from copy import deepcopy

from .actions import ACTION_NAMES


class EpisodeHistory:
    def __init__(self, limit=16):
        self.recent = deque()
        self.limit = limit
        self.older = Counter()
        self.older_targets = Counter()

    @staticmethod
    def submission(turn, descriptor=None):
        receipt = {'action': ACTION_NAMES[turn.choice] if turn.choice in range(len(ACTION_NAMES)) else 'INVALID'}
        for key in ('direction', 'angle', 'clockwise', 'duration', 'target_location_id'):
            value = getattr(turn, key, None)
            if value is not None:
                receipt[key] = value
        if descriptor:
            # A past local descriptor is evidence, never an actionable old handle.
            receipt['selected_local_move'] = {key: deepcopy(value) for key, value in descriptor.items()
                                               if key != 'affordance_id'}
        return receipt

    def complete(self, submission, result, before, after, displacement_m):
        receipt = {**deepcopy(submission), 'result': deepcopy(result),
                   'heading_before_deg': round(before), 'heading_after_deg': round(after),
                   'displacement_m': round(displacement_m, 2)}
        self.recent.append(receipt)
        if len(self.recent) > self.limit:
            old = self.recent.popleft()
            self.older[(old['action'], old['result'].get('result'))] += 1
            target = old.get('selected_local_move')
            if target:
                key = json.dumps(target, sort_keys=True)
                self.older_targets[(key, old['result'].get('result'))] += 1

    def snapshot(self):
        return {'recent': deepcopy(list(self.recent)),
                'older_action_outcomes': [{'action': a, 'result': r, 'count': n}
                                          for (a, r), n in sorted(self.older.items())],
                'older_selected_move_outcomes': [{'descriptor': json.loads(t), 'result': r, 'count': n}
                                                for (t, r), n in sorted(self.older_targets.items())]}
