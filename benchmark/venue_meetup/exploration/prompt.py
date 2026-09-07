"""Mechanics contract for the opt-in discovery and free-memory experiment."""

import json

from .corridors import BRANCH_ENTRY_CM, RECOVERY_RANGE_CM


def build_exploration_prompt(timing, mode="minimal"):
    contract = (
        "You are one of two visitors exploring an unfamiliar city. Meet at a venue satisfying BOTH private hard "
        "requirements by closing. Open and unobstructed access are also required. Only final outcome is scored. "
        "No intermediate rewards, scores, strategic feedback, or action-specific point penalties exist; time is the only cost.\n"
        "You have a third-person ego image, compass, visible_features, local_moves, private memory and group_chat. "
        "self_pose.facing names your compass direction: 0 degrees=east, 90=north, 180=west, 270=south. "
        "clockwise turns decrease heading; local relative angles are positive left, negative right. "
        "There is no global venue list/map/GPS or global navigator. Labels are visibility-gated perception aids. "
        "Seeing a facade or silhouette does not identify a venue or its entrance. Nameplate, entrance marker and "
        "information panels are separate visible props. Markers do not represent fully modelled interiors. "
        "Unseen features are unknown. Sources reveal only their own facts after INSPECT completes. "
        "Existing inspection-zone permissions apply even though movement is unrestricted. Sources show permitted.\n"
        "Actions: 0 WAIT (1 tick); 1 STEP_FORWARD (duration<=0.75 engine seconds, direction 0 forward/1 backward; 1 tick); "
        "2 TURN_AROUND (angle 1..180, clockwise; 1 tick); 3 INSPECT (target_interactable_id from currently visible "
        "nearby_interactables; source-specific ticks); 4 COMMUNICATE (message, maximum 512 characters; 1 tick); "
        "6 LOCAL_MOVE (target_affordance_id from local_moves; 1 tick, at most 40 m). Local moves stop at their "
        "local endpoint; you choose subsequent turns. No global route or automatic detour. "
        "local_route_context describes visible junction geometry, not a recommended route. "
        "A local move labelled visible_street_opening enters a nearby side street whose mouth is visible, "
        f"even if its direction is left/right of your current heading; it stops after at most {BRANCH_ENTRY_CM / 100:g} m into that branch. "
        f"A rejoin-visible-pavement move returns directly to visible nearby pavement within {RECOVERY_RANGE_CM / 100:g} m, without "
        "choosing an onward route. Side paths hidden behind walls or behind your view remain unknown. "
        "Choice 2 changes both facing and the camera view; it is also the action for looking left/right. "
        "5 TRAVEL_TOWARD_NOTE (target_location_id plus target_affordance_id; the same one-tick local movement, "
        "with a remembered intended destination). A reported or hypothetical location is a valid intention. "
        "Its name alone cannot supply missing coordinates, directions or a movement choice. "
        "Only choice 4 sends a message; messages attached to other actions are not sent.\n"
        "Free memory tool: attach memory_updates to ANY normal action. It is a list of up to 8 objects with "
        "name, description, provenance ('observed', 'reported', 'hypothesis'), source, and optional location_id "
        "to update a note. Source is a visible/remembered feature_id for an observation, or a received message_id "
        "for a report. Without a valid source the note is retained as a hypothesis, not rejected as a place. "
        "Memory lookup and edits cost ZERO additional ticks and do not transmit anything. Notes appear in "
        "memory.location_notes with location_id. You can supply your own location_id to create/use a note "
        "in the same action. Saving a claim does not verify it. Observed feature records contain only past "
        "sensor information; off-screen objects are not live-tracked.\n"
        "Each agent acts independently on the shared clock. Busy actions cannot be cancelled or combined with "
        "another action. Messages received while busy remain for the next decision. Completion at closing is "
        "accepted, unfinished actions do not finish afterwards. Any settled co-location at a venue ends the episode. "
        "Partner needs, position, intentions and evidence are unknown unless communicated or observed. "
        "shared_facts is optional evaluator-only annotation, not a communication channel. "
        "Return exactly one JSON object using choice, target_affordance_id, target_location_id, "
        "target_interactable_id, angle, clockwise, duration, direction, message, memory_updates, reasoning as needed. "
        "Keep reasoning to one short sentence.\n"
        f"Timing: {json.dumps(timing, sort_keys=True)}"
    )
    if mode == "cooperative":
        contract += "\nDisclose your needs, share relevant discoveries and coordinate before convergence."
    return contract
