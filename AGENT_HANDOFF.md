# Venue Meetup: handoff for the next agent

Prepared 2026-09-14. Branch: `codex/better-embodied-exploration`.
Read this summary, then `AGENTS.md`, `PROJECT_HANDOFF.md`, and
`benchmark/venue_meetup/exploration/README.md` before running or changing anything.
`changelog.md` preserves the iteration history and observed failures.

## Purpose and development so far

This is a two-agent hidden-profile social benchmark in an Unreal city. Each
visitor has private hard requirements. Agents must discover and inspect venues,
communicate relevant evidence and needs, and physically meet at a group-feasible
venue before shops close. The intended challenge is information gathering and
coordination, not remembering routes or controlling locomotion.

The scene evolved from sparse buildings into continuous street frontages,
distinct restaurants/houses/bookshop/bar/tall-building types, connected blocks,
alleys and roads inspired by dense mixed-use Rosebank. A parameterized family
supports 3x3, 5x5 and 7x7 blocks (4/8/12 candidate venues); the older 9x9 city
playtest is retained. These are prototype shells, not authored working interiors.
The current experiment is `rosebank_grid_3x3_exploration_v1`: nine blocks, four
candidate venues, two agents, balanced north/south frontages and two venues per
fixed inspection zone. Blocks are not the same as venues.

We added four individually inspectable outdoor information sources per venue,
varied private needs, paid 512-character communication, a visible closing clock,
independent multi-tick actions, and post-episode movement minimap PNG/MP4 files.
The default budget is 17:30-18:00: 60 shared 30-second ticks. The 100-step CLI
setting is a decision-round safety cap, not 100 simulated ticks. Time is the
only action cost; no intermediate reward or strategic scoring feedback is sent
to agents. Final scores are graded, but an unsuitable meetup is not task success.
Settled co-location can end the episode before closing.

## Why the exploration version initially failed

The targeted reference supplied a candidate directory and destination-level
waypoint navigation. MiniMax solved its recorded 5x5 case in 36/60 ticks.
Exploration removed the directory, global cues and destination routing while
retaining the deadline. Agents had to find nameplates, orient toward panels,
choose each local street segment and remember return routes.

This introduced navigation as a confound. Genuine defects also included hidden
side-street options, inflated obstacle buffers blocking valid approaches,
head-on pawn deadlocks, and an invisible meeting boundary. Corrections added
junction/recovery choices, measured footprint clearance, bounded pedestrian
passing, clearer source contracts, private action/sent-message history, staged
entrance discovery and visible ground meeting markers. Physical checks passed
but model runs still failed. See the changelog for the separate evidence.
GPT-6 Astra Low authored the implementation under primary orchestration.

## Current approved navigation contract

- Discovery stays embodied and private: camera images plus visibility-gated
  labels/local movement choices. No global directory, GPS or map. This is
  assisted perception, not pixel-only navigation. Generic building visibility
  does not identify a venue; reading a nameplate does.
- Identified venues enter `memory.known_destinations`. `NAVIGATE` (numeric 7,
  `target_location_id`) automatically walks a controller-planned route from the
  actual current pose into that venue's existing meeting region.
- Travel is not teleportation or free: at least one tick, otherwise
  ceil(planned route metres / 40) ticks. It is noninterruptible while busy.
  Known entries expose duration estimates, not route coordinates. Clear nearby
  connectors join the authored graph; physical blockages can still occur.
- Paid delivered chat mentioning an exact known venue name or opaque location ID
  transfers that destination reference to the recipient's private memory. The
  sender must already know it. Matching uses delivered/truncated text and frozen
  sender knowledge, not a global name lookup. Recipients can forward references.
- Location sharing does not transfer inspected facts, verify suitability,
  share arbitrary notes, or grant inspection permission. Guessed names and
  hypothetical notebook entries do not unlock routes.
- Existing local discovery actions remain. Numeric 0..6 are unchanged;
  `TRAVEL_TOWARD_NOTE` is still local movement, distinct from `NAVIGATE`.

Sources remain hours/open (1 tick), access/step-free plus unobstructed approach
(2), services/food-drink (2), and meeting-area/capacity, shelter, noise, crowding
(3). Inspection requires current physical visibility and permission; evidence
arrives on completion. A shell's appearance does not establish randomized
suitability. Fixed inspection zones do not change when an agent moves.

## Latest validation and model results

The update passed 538 offline tests and eight physical journeys across all four
venues: an owner's return after moving away plus a recipient's travel after
paid sharing. Every journey matched its advertised tick duration and transferred
no source evidence. This used evaluator initial poses; it was a mechanical
check, not an end-to-end exploration policy. Tests were rerun for this handoff.

The 2026-09-08 MiniMax-M3 comparison retained seeds 31/7, thinking disabled,
8192 output-token ceiling, temperature 0, 640x360 cameras/model width 640,
physical speed 1000 and the same 30-minute budget. Hidden scenarios matched the
previous grounded-marker runs except for artifact paths; runtime source stayed
frozen and is snapshotted with the local run.

| Seed | Previous score | Latest result |
| --- | --- | --- |
| 31 | 0.0, no meetup | 1.0, valid Cedar Restaurant meetup in 20 ticks (17:40); 32 decisions, 6 messages |
| 7 | 0.0, no meetup | 0.25, Jade Shop meetup in 30 ticks (17:45), but capacity failed; 49 decisions, 11 messages |

All five high-level destination commands completed, including one paid
already-arrived no-op. No explicit policy errors, null responses or artifact
errors were recorded. Seed 31 corrected an invented step-free requirement
through chat. Seed 7 knowingly accepted space for one despite a two-person hard
requirement instead of searching further. That failure was not an inability to
physically converge. Two seeds do not establish calibrated difficulty, reliable
success rates or statistical causality.

## Code and local evidence

Key modules under `benchmark/venue_meetup/exploration/`:
`destinations.py` (private references/sharing), `known_navigation.py` (actual-pose
routing), `env.py` (scheduler integration), `actions.py`/`prompt.py` (interface),
`features.py` (visibility), `memory.py`/`history.py` (private context), and
`destination_smoke.py` (physical diagnostic). Shared `targeted_env.py` and
`timed_navigation.py` retain the targeted reference. CLI defaults to `targeted`;
select `--protocol exploration --walk` for this experiment.

Local ignored evidence under `runs/venue_meetup/`:

- `grounded_destinations_v1_minimax_pair_20260908/`: latest summary, chat logs,
  raw observations/responses, trajectories, minimap PNG/MP4 and source snapshot.
- `known_destinations_v1_physical_20260908/`: physical reports and camera images.
- `fairness_v7_grounded_meetup_minimax_pair/`: previous matched model failures.

Generated artifacts and the external Unreal package are NOT part of the Git
push. A fresh clone receives code and recorded summaries, not local images,
transcripts or the executable. Ask the user for artifacts if replay is needed.

## Next work and operating boundaries

Suggested next work, not automatically authorized: evaluate more matched seeds;
separate requirement-tracking/communication failures from discovery and physical
failures; establish an information-respecting reference policy and calibrate
timing before scaling maps. Do not restore a global directory, make travel free,
loosen hard requirements or add runtime rewards just to force wins. No automatic
experiment continuation or background monitoring is scheduled.

Use `.venv/Scripts/python.exe` and the external Unreal empty-map backend from
`PROJECT_HANDOFF.md`. MiniMax-M3 accepts `disabled` or `adaptive`, not `enabled`.
Unusable provider outputs are incomplete/unscored; ordinary invalid agent actions
still cost time. Keep credentials in ignored local environment configuration:
never print them, copy them into artifacts, or commit them. No Unreal/model run
was started for this handoff/push request.
