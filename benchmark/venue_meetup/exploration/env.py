"""Opt-in local discovery adapter over the independently timed scheduler."""

from copy import deepcopy
from dataclasses import asdict

from benchmark.venue_meetup._core.action_space import sanitize_turn
from benchmark.venue_meetup.interactions import action_durations
from benchmark.venue_meetup.observations import compass_label
from benchmark.venue_meetup.targeted_env import TargetedVenueEnv

from .actions import LOCAL_MOVE, ExplorationTurn
from .features import ExplorationFeatures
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
        self.memory = DiscoveryMemory(self.agent_ids)
        self.interactions = ExplorationFeatures(self)
        self.local_navigation = LocalNavigator(self)
        self.memory_results = {agent: [] for agent in self.agent_ids}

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
        allowed = ("result", "reason", "evidence", "started_tick", "completed_tick", "duration_ticks", "arrived", "interaction_id")
        public = {key: deepcopy(result[key]) for key in allowed if key in result}
        if result.get("venue_id") in self.interactions.aliases:
            public["venue_id"] = self.interactions.aliases[result["venue_id"]]
        return public

    def _build_observations(self, inboxes=None):
        frames = self._capture_frames("lit")
        masks = self._capture_frames("object_mask")
        observations = {}
        for agent in self.agent_ids:
            kin = self.get_kinematic_state(agent)
            position, yaw = (kin["position"].x, kin["position"].y), kin["yaw_deg"]
            ready = agent in self.ready_agent_ids
            frame = self._enhance_frame(frames[agent]).copy()
            visible, sources, approaches = self.interactions.sense(agent, position, yaw, frame, masks[agent], remember=ready)
            moves = self.local_navigation.options(agent, position, yaw, approaches) if ready else []
            messages = [message.compact_for_recipient() for message in self.bus.inboxes[agent]]
            spec = next(item for item in self.scenario.agents if item.agent_id == agent)
            evidence = {self.interactions.aliases[ident]: list(sentences)
                        for ident, sentences in self.revealed_evidence.get(agent, {}).items()}
            observations[agent] = {
                "protocol": "exploration_v1", "local_navigation_version": "junction_openings_v2",
                "perception_assistance": "visibility-gated labels and local corridor/opening geometry",
                "agent_id": agent, "step": self.step_index, "roster": list(self.agent_ids),
                "objective": "Find a venue satisfying both visitors' hard requirements and meet there by closing.",
                "private_constraint": "; ".join(item.private_constraint for item in self.scenario.agents)
                if self.shared_constraints else spec.private_constraint,
                "inspection_zone": self._agent_zone.get(agent), "info_partition": self.info_partition,
                "closing_clock": self.timing.snapshot(self.step_index), "timing_config": asdict(self.timing),
                "own_activity": self.scheduler.activity(agent),
                "self_pose": {"heading_deg": round(yaw), "facing": compass_label(yaw),
                              "convention": "0=east, 90=north, 180=west, 270=south; clockwise turns decrease heading."},
                "ego_view": frame, "visible_features": visible, "nearby_interactables": sources,
                "local_moves": moves,
                "local_route_context": deepcopy(self.local_navigation.context[agent]) if ready else {},
                "memory": self.memory.snapshot(agent),
                "memory_update_results": deepcopy(self.memory_results[agent]),
                "group_chat": [{**message, "message_id": f"{message['sender']}:{message['step']}"} for message in messages],
                "known_venue_evidence": evidence,
                "last_action": self._public_result(self.last_actions_internal.get(agent)),
                "last_inspect_result": self._public_result(self.last_inspections_internal.get(agent)),
                "action_durations_ticks": {**action_durations(), "LOCAL_MOVE": 1, "REMEMBER_LOCATION": 0,
                                           "NAVIGATE": "One local move toward a notebook destination; never global routing."},
            }
        return observations

    def _prepare(self, agent, raw):
        turn = ExplorationTurn.from_json(raw)
        self.memory_results[agent] = [self.remember_location(agent, update) for update in turn.memory_updates]
        payload, duration = {}, 1
        if turn.choice in (LOCAL_MOVE, 5):
            note = self.memory.notes[agent].get(turn.target_location_id)
            move = self.local_navigation.resolve(agent, turn.target_affordance_id)
            if move is None or (turn.choice == 5 and note is None):
                payload["failure"] = {"result": "LOCAL_MOVE_FAILED",
                                      "reason": "Choose a currently offered local move. Destination travel also requires your location_id note."}
            else:
                payload["local_move"] = move
                payload["destination_note"] = deepcopy(note)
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
        self.scheduler.start(agent, turn, duration, payload)

    def _complete(self, agent, pending):
        if "local_move" in pending.payload:
            result = self.local_navigation.execute(agent, pending.payload["local_move"])
            result.update(turn=pending.turn.compact(), started_tick=pending.started_tick,
                          completed_tick=self.step_index, duration_ticks=self.step_index - pending.started_tick)
            return result
        return super()._complete(agent, pending)

    def step(self, turns):
        observations, rewards, done, info = super().step(turns)
        info["discovery_events_internal"] = deepcopy(self.memory.events)
        info["notebooks_internal"] = deepcopy(self.memory.notes)
        return observations, rewards, done, info
