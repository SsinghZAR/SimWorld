"""Opt-in local discovery adapter over the independently timed scheduler."""

import math
from copy import deepcopy
from dataclasses import asdict

from benchmark.venue_meetup._core.action_space import sanitize_turn
from benchmark.venue_meetup.interactions import action_durations
from benchmark.venue_meetup.observations import compass_label
from benchmark.venue_meetup.targeted_env import TargetedVenueEnv

from .actions import LOCAL_MOVE, NAVIGATE, ExplorationTurn
from .destinations import KnownDestinations
from .features import ExplorationFeatures
from .history import EpisodeHistory
from .known_navigation import KnownNavigator
from .memory import DiscoveryMemory
from .movement import LocalNavigator


class ExplorationEnv(TargetedVenueEnv):
    def __init__(self, *args, **kwargs):
        if kwargs.get("full_shared_information"):
            raise ValueError("Full-information exploration control is not implemented; use targeted reference.")
        if kwargs.get("navigate_mode", "walk") != "walk":
            raise ValueError("Exploration requires physical walking (--walk).")
        kwargs["navigate_mode"] = "walk"
        kwargs["no_coarse_map"] = True
        super().__init__(*args, **kwargs)
        if self.scenario.layout is None:
            raise ValueError("Exploration requires an authored district layout.")
        self._reset_exploration()

    def _reset_exploration(self):
        self._exploration_geometry = None
        self.memory = DiscoveryMemory(self.agent_ids)
        self.interactions = ExplorationFeatures(self)
        self.local_navigation = LocalNavigator(self)
        self.memory_results = {agent: [] for agent in self.agent_ids}
        self.histories = {agent: EpisodeHistory() for agent in self.agent_ids}
        self.unsent_receipts = {agent: [] for agent in self.agent_ids}
        self.destinations = KnownDestinations(self.agent_ids)
        self.known_navigation = KnownNavigator(self)
        self._destination_send_knowledge = {}
        self._destination_messages_seen = 0

    def _spawn_static_scene(self):
        super()._spawn_static_scene()
        from .geometry import ExplorationGeometry
        self._exploration_geometry = ExplorationGeometry(self.scenario)

    def _make_interactions(self):
        return ExplorationFeatures(self)

    def reset(self):
        self._reset_exploration()
        return super().reset()

    def remember_location(self, agent, update):
        """Free private memory tool; does not advance the clock or move anyone."""
        if agent not in self.ready_agent_ids or self.terminated:
            raise ValueError("Only an available agent can edit its notebook.")
        inbox = [message.compact_for_recipient() for message in self.bus.inboxes[agent]]
        return self.memory.remember_location(agent, update, tick=self.step_index, inbox=inbox)

    def _public_result(self, result):
        if not result:
            return None
        # Do not reserialize arbitrary internal records or canonical raw turn IDs.
        allowed = ("result", "reason", "evidence", "started_tick", "completed_tick", "duration_ticks", "arrived", "interaction_id", "moved_distance_m", "reached_local_target", 'target_location_id', 'destination_name')
        public = {key: deepcopy(result[key]) for key in allowed if key in result}
        if result.get("venue_id") in self.interactions.aliases:
            public["venue_id"] = self.interactions.aliases[result["venue_id"]]
        return public

    def _group_chat(self, agent):
        received = [{**m.compact_for_recipient(), 'status': 'received'} for m in self.bus.inboxes[agent]]
        sent = [{**m.compact_for_recipient(), 'status': 'sent', 'delivered': bool(m.delivered_to)}
                for m in self.bus.transcript if m.sender == agent]
        return [{**m, 'message_id': f"{m['sender']}:{m['step']}"}
                for m in sorted(received + sent + self.unsent_receipts[agent], key=lambda m: (m['step'], m['sender']))]

    def _build_observations(self, inboxes=None):
        # Delivery references use knowledge frozen at action submission, before
        # any newly sensed names in this observation can ground a past guess.
        for message in self.bus.transcript[self._destination_messages_seen:]:
            known = self._destination_send_knowledge.pop((message.step, message.sender), ())
            if not self.no_communication:
                self.destinations.receive(message, known)
        self._destination_messages_seen = len(self.bus.transcript)
        self._destination_send_knowledge = {key: value for key, value in self._destination_send_knowledge.items()
                                            if key[0] > self.step_index}
        frames = self._capture_frames("lit")
        masks = self._capture_frames("object_mask")
        observations = {}
        for agent in self.agent_ids:
            kin = self.get_kinematic_state(agent)
            position, yaw = (kin["position"].x, kin["position"].y), kin["yaw_deg"]
            ready = agent in self.ready_agent_ids
            frame = self._enhance_frame(frames[agent]).copy()
            visible, sources, approaches = self.interactions.sense(agent, position, yaw, frame, masks[agent], remember=ready)
            if ready:
                for record in visible:
                    if record['kind'] == 'nameplate':
                        alias = record['venue_id']
                        self.destinations.observe(agent, alias, record['label'],
                                                  self.interactions.reverse_aliases[alias], record['feature_id'])
            moves = self.local_navigation.options(agent, position, yaw, approaches) if ready else []
            spec = next(item for item in self.scenario.agents if item.agent_id == agent)
            evidence = {self.interactions.aliases[ident]: list(sentences)
                        for ident, sentences in self.revealed_evidence.get(agent, {}).items()}
            memory = self.memory.snapshot(agent)
            memory['known_destinations'] = self.destinations.snapshot(agent)
            if ready:
                for destination in memory['known_destinations']:
                    try:
                        route = self.known_navigation.plan(agent, self.destinations.resolve(agent, destination['location_id']))
                        destination['estimated_duration_ticks'] = len(route.chunks)
                    except ValueError:
                        destination['estimated_duration_ticks'] = None
            activity = self.scheduler.activity(agent)
            pending = self.scheduler.pending.get(agent)
            if pending and 'known_destination' in pending.payload:
                destination = pending.payload['known_destination']
                activity.update(target_location_id=destination.location_id, destination_name=destination.name)
            observations[agent] = {
                "protocol": "exploration_v1", "local_navigation_version": "fairness_v3",
                'discovery_version': 'staged_frontage_v2',
                'destination_navigation_version': 'grounded_destinations_v1',
                "perception_assistance": "visibility-gated labels and local corridor/opening geometry",
                "agent_id": agent, "step": self.step_index, "roster": list(self.agent_ids),
                "objective": "Find a venue satisfying both visitors' hard requirements and meet there by closing.",
                "private_constraint": "; ".join(item.private_constraint for item in self.scenario.agents)
                if self.shared_constraints else spec.private_constraint,
                "inspection_zone": self._agent_zone.get(agent), "info_partition": self.info_partition,
                "closing_clock": self.timing.snapshot(self.step_index), "timing_config": asdict(self.timing),
                "own_activity": activity,
                "self_pose": {"heading_deg": round(yaw), "facing": compass_label(yaw),
                              "convention": "0=east, 90=north, 180=west, 270=south; clockwise turns decrease heading."},
                "ego_view": frame, "visible_features": visible, "nearby_interactables": sources,
                "local_moves": moves,
                "local_route_context": deepcopy(self.local_navigation.context[agent]) if ready else {},
                "memory": memory,
                "memory_update_results": deepcopy(self.memory_results[agent]),
                "group_chat": self._group_chat(agent),
                "own_action_history": self.histories[agent].snapshot(),
                "known_venue_evidence": evidence,
                "last_action": self._public_result(self.last_actions_internal.get(agent)),
                "last_inspect_result": self._public_result(self.last_inspections_internal.get(agent)),
                "action_durations_ticks": {**action_durations(), "LOCAL_MOVE": 1, "REMEMBER_LOCATION": 0,
                                           "NAVIGATE": f"Known destination: ceil(physical route metres / {self.timing.travel_metres_per_tick:g}), minimum 1 tick.",
                                           "TRAVEL_TOWARD_NOTE": 1},
            }
        return observations

    def _prepare(self, agent, raw):
        turn = ExplorationTurn.from_json(raw)
        self.memory_results[agent] = [self.remember_location(agent, update) for update in turn.memory_updates]
        payload, duration = {}, 1
        descriptor = None
        if turn.action_error:
            payload['failure'] = {'result': 'ACTION_FAILED', 'reason': turn.action_error}
        elif turn.choice == NAVIGATE:
            destination = self.destinations.resolve(agent, turn.target_location_id)
            if destination is None:
                payload['failure'] = {'result': 'NAVIGATE_FAILED', 'reason': 'Choose a location_id from your known_destinations.'}
            else:
                payload['known_destination'] = destination
                try:
                    route = self.known_navigation.plan(agent, destination)
                    payload['route'], duration = route, len(route.chunks)
                except ValueError:
                    payload['failure'] = {'result': 'NAVIGATE_FAILED', 'reason': 'No physical route is currently available from here.'}
        elif turn.choice in (LOCAL_MOVE, 5):
            note = self.memory.notes[agent].get(turn.target_location_id)
            move = self.local_navigation.resolve(agent, turn.target_affordance_id)
            if move is None or (turn.choice == 5 and note is None):
                payload["failure"] = {"result": "LOCAL_MOVE_FAILED",
                                      "reason": "Choose a currently offered local move. Destination travel also requires your location_id note."}
            else:
                payload["local_move"] = move
                payload["destination_note"] = deepcopy(note)
                descriptor = move.public(self.local_navigation.offered_at[agent], self.local_navigation.offered_yaw[agent])
        elif turn.choice == 3:
            error = self.interactions.precheck(agent, turn)
            if error:
                payload["failure"] = {"result": "INSPECT_FAILED", "reason": error}
            else:
                duration = self.interactions.points[turn.target_interactable_id].kind.ticks
        elif turn.choice in (0, 1, 2, 4):
            # No hidden relative-angle resolver for turning or description aliases.
            clamped = sanitize_turn(turn)
            turn = ExplorationTurn(**{**turn.compact(), **clamped.compact()})
        else:
            payload["failure"] = {"result": "ACTION_FAILED", "reason": "Unsupported action."}
        kin = self.get_kinematic_state(agent)
        payload['history_submission'] = self.histories[agent].submission(turn, descriptor)
        payload['history_pose'] = ((kin['position'].x, kin['position'].y), kin['yaw_deg'])
        if turn.choice == 4:
            payload['destination_send_knowledge'] = self.destinations.frozen(agent)
        self.scheduler.start(agent, turn, duration, payload)

    def _walk_segment(self, agent, point, *, last_venue):
        pending = self.scheduler.pending.get(agent)
        if not pending or 'known_destination' not in pending.payload:
            return super()._walk_segment(agent, point, last_venue=last_venue)
        start = self._actor_xy(self.get_agent_state(agent).actor_name)
        if last_venue is not None and last_venue.region.contains(start):
            return 0.0, True
        if not self.local_navigation.clear(start, point):
            return 0.0, False
        settings = self.walk_waypoint_radius, self.min_step_duration, self.max_step_duration
        try:
            self.walk_waypoint_radius = min(self.walk_waypoint_radius, 20.0)
            self.min_step_duration = min(self.min_step_duration, .02)
            self.max_step_duration = min(self.max_step_duration, .2)
            return super()._walk_segment(agent, point, last_venue=last_venue)
        finally:
            self.walk_waypoint_radius, self.min_step_duration, self.max_step_duration = settings

    def _complete(self, agent, pending):
        if "local_move" in pending.payload:
            result = self.local_navigation.execute(agent, pending.payload["local_move"])
            result.update(turn=pending.turn.compact(), started_tick=pending.started_tick,
                          completed_tick=self.step_index, duration_ticks=self.step_index - pending.started_tick)
        else:
            result = super()._complete(agent, pending)
        if 'known_destination' in pending.payload:
            destination = pending.payload['known_destination']
            result.update(target_location_id=destination.location_id, destination_name=destination.name)
        kin = self.get_kinematic_state(agent)
        position = (kin['position'].x, kin['position'].y)
        before, heading = pending.payload.get('history_pose', (position, kin['yaw_deg']))
        displacement = math.dist(before, position) / 100
        if pending.turn.choice in (1, 5, LOCAL_MOVE, NAVIGATE):
            result['moved_distance_m'] = round(result.get('moved_cm', displacement * 100) / 100, 2)
        self.histories[agent].complete(pending.payload.get('history_submission', {}),
                                       self._public_result(result), heading, kin['yaw_deg'], displacement)
        if pending.turn.choice == 4:
            self._destination_send_knowledge[(self.step_index, agent)] = pending.payload.get('destination_send_knowledge', ())
        if self.no_communication and pending.turn.choice == 4 and pending.turn.message:
            self.unsent_receipts[agent].append({'sender': agent, 'step': self.step_index,
                                               'content': pending.turn.message[:512].rstrip(),
                                               'status': 'not_sent_communication_disabled', 'delivered': False})
        return result

    def step(self, turns):
        observations, rewards, done, info = super().step(turns)
        info["discovery_events_internal"] = deepcopy(self.memory.events)
        info["notebooks_internal"] = deepcopy(self.memory.notes)
        return observations, rewards, done, info
