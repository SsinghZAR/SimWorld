# Local discovery and private memory prototype

This is an **opt-in experiment**, not a replacement for the targeted social
reference. The default CLI protocol remains `targeted`.

See [validation.md](validation.md) for the completed test record: 412 offline
tests and 30 live preflight checks passed; the first completed MiniMax exploration
episode failed to discover a named venue or meet up before closing (score 0.0).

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
- Named destination travel uses a private notebook note plus a local movement
  choice. It works for partner reports as well as first-hand places; it is not a
  hidden-map lookup by venue name or ID.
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
