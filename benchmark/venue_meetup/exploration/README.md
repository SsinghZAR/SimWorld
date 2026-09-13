# Local discovery and private memory prototype

This is an **opt-in experiment**, not a replacement for the targeted social
reference. The default CLI protocol remains `targeted`.

## Grounded destination navigation (current)

`destination_navigation_version: grounded_destinations_v1` adds one-command
physical navigation after discovery. A currently visible nameplate registers
that venue in the observing agent's private `memory.known_destinations`. Generic
buildings, entrance/meeting markers, source panels and guessed names do not.
Entries contain an opaque `location_id`, learned name, observed/reported
provenance and its feature/message source. No global directory, coordinates,
waypoints, off-screen bearings or source evidence is added.

Use `{"action":"NAVIGATE","target_location_id":"<known location_id>"}`
(numeric choice 7). The controller plans from the actual pawn position, follows
clear authored street/frontage waypoints, and walks into the existing meeting
region. Travel occupies `max(1, ceil(route metres / travel_metres_per_tick))`
shared ticks (40m/tick by default), including a paid tick when already there.
It is busy/noninterruptible; messages can arrive during travel. Known destinations
show an estimated duration from the current position; unavailable routes show
null. The advertised cost follows planned physical distance, not the number of
junctions. Existing physical collision failures can end travel early with a
generic result, and deadline settlement rules remain unchanged.

Only an actual delivered paid COMMUNICATE message can share a grounded route
reference. Mention the exact full learned name (case-insensitive) or opaque ID
already known to the sender. Matching uses the delivered 512-character text,
full token boundaries and the sender's knowledge frozen at submission; duplicate
ambiguous names do not choose a destination. A recipient can forward the reference
in a later message. Sharing a reference transfers neither truth of suitability
claims, source facts, notebook entries nor inspection rights. Disabled/dropped
messages, structured evaluator claims alone and same-tick newly seen names do not
transfer destinations.

The free `location_notes` notebook stays separate: arbitrary reported/hypothetical
notes remain valid notes but cannot unlock NAVIGATE. Existing choices 0..6 are
unchanged; `MOVE_LOCAL` remains agent-selected local movement and
`TRAVEL_TOWARD_NOTE` remains a note plus a current local affordance.

Controller connectors are limited to clear nearby (at most 20m) authored segments
or frontage paths, including a short direct connection to a nearby known meeting
target. Solid footprints are not shrunk. Graph routing never uses stale spawn-node
state or a straight route through walls. The route executor rechecks actual
position-to-waypoint clearance and restores its temporary stopping settings.

Physical diagnostic, no model/API calls:

```powershell
.\.venv\Scripts\python.exe -m benchmark.venue_meetup.exploration.destination_smoke `
  --all-venues --output runs/venue_meetup/known_destination_preflight
```

Each case uses one evaluator-only nameplate pose, an actual local move outside
the meeting region, a timed physical return, then paid name sharing and a cold
gateway-to-destination recipient journey. It checks measured movement, duration,
arrival and no source-evidence transfer. This is a mechanical diagnostic, not a
social-policy success. Current offline validation: 538 tests pass. The parent-run
all-four-venue check at `runs/venue_meetup/known_destinations_v1_physical_20260908`
passed all eight nonzero owner-return/recipient journeys with exact advertised
tick durations and no source-evidence transfer. No model/API run was performed
for this update; detailed physical results are recorded in `changelog.md`.

MiniMax-M3 accepts `--reasoning adaptive` or `--reasoning disabled`; `enabled`
is rejected before backend/client construction. Exploration provider errors or
absent/unusable structured responses abort the case before an action tick.
Offending model records and `policy_failure.json` are preserved with an
`incomplete` status; the aborted case receives no final task score. Explicit WAIT
and invalid actions supplied as JSON retain their existing paid semantics.

## Balanced layout and staged frontage discovery

The opt-in `rosebank_grid_3x3_exploration_v1` template places two venues in each
inspection zone, on inward-facing northern and southern corner frontages. The
same modified plan builds venues, entrances, meeting regions and surrounding
massing. Original 3x3/5x5/7x7/9x9 templates retain their prior geometry and data.
Venue suitability does not determine site placement; gateways and timing remain
the same. This geometry change is a separate experimental condition.

`discovery_version: staged_frontage_v2` uses modest physically rendered generic
entrance markers with small elevated perpendicular signs, composed of known
packaged table props. Signs sit at 4.5m with a 25cm outward offset; their measured
lower bound is above 3m, keeping eye-level source sightlines clear.
Entrance spotting is limited to 60m, nameplate reading to 35m and source reading
to 12m, with current masks, front-facing gates and the existing pixel thresholds.
Markers are visual aids, not functioning doors or interiors. An unnamed entrance
has only its opaque feature handle, generic label and local bearing/distance.
After a nameplate is observed, visible features of that physical frontage can
carry its opaque place alias. This is an assisted frontage association, not a
new revelation of source properties. Every source retains its separate mask.

Existing landmark actors receive labels only when their masks appear in the
current view. Their private remembered records retain no live off-screen bearing
or distance. No global landmark list or inferred street signs are supplied.
Inspection permission is a fixed source/venue assignment for the episode;
changing position cannot grant permission. Movement and meeting remain allowed.

Natural-approach diagnostic:

```powershell
.\.venv\Scripts\python.exe -m benchmark.venue_meetup.exploration.frontage_smoke `
  --template-id rosebank_grid_3x3_exploration_v1 --seed 7 `
  --output runs/venue_meetup/frontage_preflight_v2
```

Each venue gets a fresh episode, one evaluator-selected adjacent street placement
30m along the pavement, then paid LOOK, visible-handle movement and inspection.
Reference LOOK headings use evaluator geometry and are not a social policy.
No street-to-panel teleport is used. Reports preserve source failures and first
source ticks; top-down/coarse-map artifacts are evaluator-only and captured after
the agent-camera checks. Navigation diagnostics separately count decisions,
completions (including busy inspections), failures, observation milestones and
distinct nameplates; these statistics are never runtime feedback.

The accepted `runs/venue_meetup/frontage_preflight_v2c/report.json` validates
four physical street-to-frontage approaches and all 16 source inspections on
the balanced 3x3 map. Its evaluator-selected LOOK headings are a physical access
check, not evidence that an unaided policy will find the same sequence.

Visible information sources expose static `reveals_traits` category coverage,
derived from the same interaction definitions that govern inspection. The prompt
explains each category; no property values are supplied before inspection.
Source panels use their information labels. Shell names, types and appearance
do not establish independently randomized properties such as shelter or seating.
Each candidate venue has one outdoor panel for each of the four source categories
along its frontage. Viewpoint, range and occlusion can hide panels from a given
view; no indoor interactions are implemented. This describes available
interactions and does not make a claim about every building asset's collision.

The visible ground meeting-point marker beside the entrance is the rendezvous
reference. One small noncolliding horizontal marker sits at each existing meeting
region center. Only its current visible mask within 20m exposes local distance
and the existing meeting radius; these are physical location facts, not occupancy,
suitability, partner state or score. Its visible approach targets the same center.
The extended frontage diagnostic records its starting position outside the region,
then checks a paid physical return from the final information panel to this marker.
This added marker check passed live at all four venues in
`runs/venue_meetup/frontage_ground_marker_final` (seed 31): all 16 source
inspections and four paid outside-to-inside marker approaches passed. This is
an evaluator-reference physical check, not a model social success. It extends the accepted
four-approach/16-inspection source preflight above.
Information panels,
including meeting-area information, are reading positions and can lie outside
the meeting region. Local `arrived`/`reached_local_target` confirms only the
selected endpoint, not venue suitability or a partner's arrival. No occupancy
signal or hidden coordinates are supplied. The balanced template
also removes misleading West/East prefixes from its central landmark names;
their IDs, positions and assets and the archived templates remain unchanged.

Local static clearance uses measured oriented venue/landmark/building boxes and
authored shell footprints with a 50cm pawn margin. This exploration-only geometry
replaces the legacy local fallback's 7m-inflated building discs, which swallowed
reachable frontage approaches. Solid facades remain blocked; shared global
navigation geometry, source masks, inspection distances and source costs remain
unchanged.

## Factual history and bounded physical passing (fairness_v3)

`local_navigation_version: fairness_v3` adds private completion receipts with
recent actions, paid completion times, measured movement and headings, plus
deterministic older action/outcome counts. Past selected move descriptions omit
their handles and cannot authorize later movement. No GPS, unseen partner state,
route recommendations, hidden IDs or intermediate scores are added. The free
notebook remains agent-written. Group chat now includes the agent's own sent
messages; disabled communication attempts are explicitly marked not delivered.

The preferred `action` field accepts WAIT, STEP_FORWARD, LOOK, INSPECT,
COMMUNICATE, TRAVEL_TOWARD_NOTE and MOVE_LOCAL. Archived numeric `choice` 0..6
remains valid; conflicting or unknown actions fail for one paid tick. LOOK
changes facing and camera view. Omit `choice` when using `action`.

Local corridor movement may make one physical sidestep of at most 1.5m around
a nearby pawn inside the selected straight segment. It cannot choose a branch,
cross a junction, bypass a wall, or detour a feature approach/recovery move.
Added path length counts against the 40m budget and can shorten the endpoint;
`reached_local_target` distinguishes this from original arrival. Normal moves
more than 39m long command a 39m endpoint and use tighter stopping strides,
reserving 1m for observed physical controller drift. Shorter real endpoints are
preserved. This is a conservative physics margin, not hard distance cancellation;
the physical smoke still checks raw measured travel against 40m. Unsafe passing
returns a factual blocked result. Controller stride/tolerance changes are local
to passing and near-cap movement and restored afterwards. Live physical validation remains separate
from social evaluation; prior prototype records below are preserved.

Action constructors and compact/JSON transports share canonical name/number
normalization; conflicting actions remain invalid after serialization. Evaluator
discovery milestones use only observations actually supplied for ready decisions,
while inspection completion counts include actions finishing during busy ticks.
The frontage CLI checks all venues in its selected template; larger-map live
coverage is not implied by the four-venue validation.

Run the evaluator-only head-on check with
`python -m benchmark.venue_meetup.exploration.pedestrian_smoke` against the
documented empty-map backend. Reports and before/after frames go under `runs/`.

## Junction and recovery interface (v2)

Observations now include `local_navigation_version: junction_openings_v2` and
`local_route_context`. At a nearby junction or bend, the geometric perception aid
checks the visible width of a street opening, not just whether a far centreline
target is straight ahead. A visible side opening can therefore offer a left/right
branch-entry move. That move stops at most 5 m into the branch; the agent chooses
its next action. Rear, distant, or occluded openings are not a global route menu.

Off-corridor agents can select a direct return to visible pavement within 20 m.
The movement does not choose an onward route, cross an occluding wall, or reveal
venue names. Looking away from all nearby routes can still yield an empty menu;
looking/turning remains an explicit paid action.

Redundant collinear sampling points inside a single graph edge no longer force
extra stops. Real graph nodes and bends remain decision boundaries, and travel
is still capped at 40 m per tick. This removes an artificial 19 m stop pattern
in the first prototype; before/after outcomes are not a side-cue-only ablation.

Each run now saves evaluator-only `navigation_diagnostics.json`: actual decision
counts with zero/one/multiple options, distinct available directions, selected
side openings/recovery moves, and movement results. None is runtime feedback.

Physical diagnostic (uses explicit evaluator-only pose placements):

```powershell
.\.venv\Scripts\python.exe -m benchmark.venue_meetup.exploration.junction_smoke `
  --output runs/venue_meetup/junction_preflight
```

See [junction_validation.md](junction_validation.md) for the update's comparison:
66/120 decisions exposed multiple directions and six side entries succeeded,
although the MiniMax episode still scored 0.0. The original prototype's separate
[validation record](validation.md) covers its 412 passing offline tests, 30 live
preflight checks, and first failed exploration episode.

## Implemented mechanics

- No public global candidate directory, map, exact target coordinates, global
  navigation cues, or hidden shortest-route estimates.
- Whole-building visibility reveals a generic facade/silhouette only. Separately
  spawned nameplates, entrance markers, and four information panels have separate
  masks, distance limits, and front-facing visibility gates. Their annotations
  appear only when the corresponding feature passes those checks.
- Each agent has its own observed-feature records. These retain last-seen
  information without live off-screen bearings or distances. Busy agents do not
  silently accumulate observations from intermediate frames they cannot act on.
- An agent-written location notebook stores observed, reported, or hypothetical
  places. A report can name a place the recipient has never seen, or even a place
  that does not exist. Saving it never queries hidden scene truth.
- Local movement follows one currently offered geometric segment or approaches
  one visible feature, for at most 40 m and one 30-second tick. It does not choose
  a subsequent turn or find a global detour. Fine stepping/turning remains available.
- NAVIGATE automatically follows a physical route only to a privately grounded
  known destination. TRAVEL_TOWARD_NOTE retains the original notebook-plus-local
  movement semantics; arbitrary notes never become hidden-map lookups.
- Existing source durations, independent scheduling, paid 512-character messages,
  private requirements, inspection zones, and final-only scoring are preserved.

## Free memory tool

`ExplorationEnv.remember_location(agent_id, update)` changes only that agent's
notebook. It advances no simulated time and performs no movement, communication,
inspection, or scene lookup. Only available agents can edit memory.

The model uses the same tool through `memory_updates` attached to its normal
action. This avoids separate model-only zero-time loops. An update adds **zero
additional ticks**; the movement/message/inspection still costs its normal time.
Sending only a note in a turn with omitted `choice` defaults to a paid WAIT, not
a separate free simulation step. Notebook retrieval is included in observations.

Example, after receiving `agent_1:8` and seeing a local movement option:

```json
{
  "choice": 5,
  "target_location_id": "courtyard_lobby",
  "target_affordance_id": "<currently offered local handle>",
  "memory_updates": [
    {
      "location_id": "courtyard_lobby",
      "name": "Lobby behind the bookshop",
      "description": "Partner reports a suitable lobby beyond the green bookshop. Take the left alley.",
      "provenance": "reported",
      "source": "agent_1:8"
    }
  ]
}
```

The notebook records the supplied claim and the actual cited message. It does not
verify that the claim matches reality. Missing/invalid provenance is stored as a
hypothesis. Observed provenance cites a previously delivered `feature_id`.
Up to eight updates may accompany an action, with at most 64 notes per agent.
Update an existing `location_id` when the notebook is full. No note is shared
unless the agent explicitly sends a normal message.

## Actions

| Choice | Meaning | Cost |
| --- | --- | --- |
| 0 | WAIT | 1 tick |
| 1 | Fine STEP_FORWARD | 1 tick |
| 2 | TURN_AROUND | 1 tick |
| 3 | INSPECT a currently visible permitted source | Source-specific 1/2/3 ticks |
| 4 | COMMUNICATE | 1 tick |
| 5 | Travel toward a notebook destination using a supplied local affordance | 1 tick |
| 6 | LOCAL_MOVE using a supplied local affordance | 1 tick |
| 7 | NAVIGATE to a grounded `memory.known_destinations` location_id | ceil(route metres / configured metres per tick), minimum 1 |
| `memory_updates` | Private notebook updates alongside the action | 0 extra ticks |

Stopping early at a junction still consumes the movement tick. Invalid attempts
consume time but receive no point penalty. In-flight inspections reveal nothing
until completion. Invalid hidden IDs receive no confirming location information.

## Running

Use the documented Unreal empty-map backend from `PROJECT_HANDOFF.md`.

```powershell
.\.venv\Scripts\python.exe -m benchmark.venue_meetup.exploration.smoke `
  --grid-size 3 --output runs/venue_meetup/exploration_preflight

.\.venv\Scripts\python.exe -m benchmark.venue_meetup.run_venue_eval `
  --protocol exploration --template-id rosebank_grid_3x3_v0 `
  --num-agents 2 --seeds 7 --policy minimax --walk --max-steps 100 `
  --speed 1000 --resolution 640x360 --vision-max-width 640 `
  --run-name exploration_minimax
```

The source preflight uses evaluator-only diagnostic placements, including
teleports. It is not a social episode. The exploration `scripted` policy is an
observation-only movement/inspection smoke, **not a guaranteed-solvability oracle**.
The full-information and global-navigation-smoke combinations are rejected rather
than silently supplying a different information condition.

Existing artifacts include the delivered chat, raw model observations/actions,
clocked top-down movement PNG/MP4, and source-view screenshots. Exploration adds
`discovery.json` with evaluator-only discovery events, notebooks, and name/ID
mappings. These mappings and the evaluator minimap are never model inputs.
Legacy canonical-ID social message metrics are marked uncalibrated for public
exploration names/aliases; consult the transcript and provenance instead of
interpreting zeros as no sharing.

## Boundaries of this prototype

This implements the discovery/memory discussion plus bounded local walking needed
to exercise it. It does **not** complete every later phase in `better_emboded.md`.

- Nameplates and entrance markers use separately spawned neutral packaged props
  and visibility-gated text annotations. They are not custom textured signs,
  functional doors, or newly authored interiors.
- Sources are spread along the existing frontage; courtyard venues and true side
  entrances are still a later layout-authoring phase. No new street-wall geometry
  or full street-kit re-authoring is claimed.
- Local affordances are a geometric perception aid derived from nearby authored
  segments and obstacle checks. The model does not receive the complete graph,
  but this is not pixel-only navigation. Matched text-only/map-assisted controls
  and deadline calibration remain necessary before visual-reasoning claims.
- The initial controlled comparison retains existing inspection zones. Replacing
  those rules with purely spatial information asymmetry remains separate work.
- A single successful or failed model run is not evidence of calibrated difficulty.
