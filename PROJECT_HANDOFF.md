# SimWorld / Venue Meetup — Project Handoff

For the concise cross-agent summary, read `AGENT_HANDOFF.md` (2026-09-14).

## User-approved follow-up — navigation to grounded destinations

Latest requested MiniMax comparison: `grounded_destinations_v1_minimax_pair_20260908`
completed with seed 31 scoring 1.0 (valid meetup, 20 ticks) and seed 7 scoring
0.25 (physical meetup, 30 ticks, failed capacity requirement). Both previous
matched seeds scored 0.0 without meeting. All five destination actions completed;
no policy/null-response or artifact errors. Frozen uncommitted source is retained
inside the run directory. Unreal is stopped. See `changelog.md`; two seeds do not
establish calibrated benchmark difficulty.

Exploration now supports named `NAVIGATE` (numeric 7) to a destination identified
through a visible nameplate or received through a delivered paid message naming
a destination the sender already knows. Public references live in private
`memory.known_destinations`; no global venue directory or source evidence is
revealed. Free hypothetical notes remain separate. Mention matching uses actual
truncated delivered text and frozen sender knowledge, so unsupported guesses and
disabled messages cannot unlock routes or inspection permission.

The controller walks authored graph/frontage routes from actual current poses,
with nearby measured-clear connectors and the existing distance-based shared
clock: ceil(route metres / 40) ticks by default, minimum one. It reuses timed
route execution and final facing/meeting-region handling; travel is busy and
noninterruptible. Existing local actions 0..6, discovery, source permissions,
layout, requirements and scoring remain unchanged. This is a newly authorized
follow-up after the closed time-box below, not a retroactive change to its runs.

Read `benchmark/venue_meetup/exploration/README.md` for the full contract. Offline
suite: 538 passed. The parent-run all-venue physical check passed at
`runs/venue_meetup/known_destinations_v1_physical_20260908/report.json`: all eight
owner-return/recipient journeys moved physically, reached their meeting region,
matched the advertised tick duration and transferred no source evidence.
The physical check itself used no model calls. The subsequent MiniMax comparison
is summarized above and in `AGENT_HANDOFF.md`; detailed validation is recorded
in `changelog.md`. Earlier uncommitted/no-push statements describe historical
checkpoints, not the current branch's publication status.
The opt-in no-model smoke checks each discovered owner's return after a real
local move and a recipient's cold gateway journey after paid reference sharing:

```powershell
.\.venv\Scripts\python.exe -m benchmark.venue_meetup.exploration.destination_smoke `
  --all-venues --output runs/venue_meetup/known_destination_preflight
```

Do not describe physical smoke results as social solving or calibrated difficulty.

## Exploration fairness iterations (2026-09-08)

Read root `changelog.md` for the ordered coding plans, failed checks, accepted
checkpoints and model comparisons from the time-boxed Astra-low iteration.
The new opt-in template is `rosebank_grid_3x3_exploration_v1`: four venues on
inward-facing northern/southern frontages, two in each fixed inspection zone.
The original 3x3/5x5/7x7/9x9 template data remain unchanged.

Exploration now has private factual action receipts and sent-message history,
bounded physical pedestrian passing, measured building-footprint clearance,
separate entrance/nameplate/source discovery, visible landmark labels and a
neutral source-category legend. Information panels are reading locations;
the visible ground meeting-point marker beside the entrance is the rendezvous
reference. It is centered on the unchanged scoring region, with visibility-gated
distance/radius metadata, not suitability or partner information. All four source categories
have outdoor panels along each candidate frontage; they need not be visible from
one viewpoint, and no indoor interactions are implemented. Local-target arrival
does not establish suitability or partner arrival. Source permissions remain
fixed; changing position does not grant them. Costs and final scoring are unchanged.

Accepted physical diagnostics: `runs/venue_meetup/pedestrian_preflight_final_fairness`
passed the head-on encounter within two actions, and
`runs/venue_meetup/frontage_preflight_v2c` passed four physical street approaches
and all 16 source inspections. The latter uses evaluator-selected LOOK headings
and is not a social-solving policy. The newer
`runs/venue_meetup/frontage_ground_marker_final` also passed all 16 source
inspections and four paid returns from outside into the existing meeting regions
using visible ground markers. The offline suite currently passes 516 tests.

Completed balanced-map MiniMax-M3 thinking-disabled seeds 7/17 under `3401f3c`
scored 0.125/0.0, with no successful meetup and zero blocked local moves.
Both exposed unverified assumptions, source-category confusion and poor route
coordination; this is not proof of calibrated difficulty. Follow-up source-contract
comparisons are recorded in `changelog.md`, including any incomplete attempts.
Final grounded-marker checkpoint `0dc572e` completed MiniMax seeds 31/7 with
scores 0.0/0.0 and no meetup. Physical checks passed, but end-to-end difficulty
is not calibrated; seed 7 still recorded four blocked moves. See
`runs/venue_meetup/fairness_v7_grounded_meetup_minimax_pair` for the final complete
transcripts, trajectories and metadata. The three-hour iteration was stopped
with the owned backend shut down; do not resume automatically.

Supported MiniMax-M3 modes are `adaptive` and `disabled`. The live API rejected
`enabled`; the CLI now rejects it before backend/client construction. Exploration
evaluation aborts on unusable/error policy records before stepping or scoring,
retaining `policy_failure.json` with status `incomplete`. Never count these cases
as failed social episodes. Valid model-selected WAIT and invalid actions encoded
as JSON objects retain their normal time cost. Malformed scalar/nonfinite action
fields become generic paid failures rather than being mislabeled provider outages.

Example current exploration command (credentials stay in local environment configuration):

```powershell
.\.venv\Scripts\python.exe -u -m benchmark.venue_meetup.run_venue_eval `
  --protocol exploration --template-id rosebank_grid_3x3_exploration_v1 `
  --num-agents 2 --seeds 7 --policy minimax --reasoning adaptive `
  --max-tokens 8192 --walk --max-steps 100 --speed 1000 `
  --resolution 640x360 --vision-max-width 640 --run-name exploration_adaptive
```

This remains assisted-perception prototype geometry, not a pixel-only benchmark
or authored working interiors. No fairness claim for the larger maps follows
from the four-venue 3x3 validation. Historical records below are retained.

## Exploration experiment (2026-09-07)

Junction/recovery follow-up: `local_navigation_version: junction_openings_v2`
adds visible street-mouth choices, short side entries, and direct local pavement
recovery. See `benchmark/venue_meetup/exploration/junction_validation.md`.
The offline suite passes 432 tests. The same 3x3 MiniMax case now exposed multiple
directions in 66/120 decisions and executed six successful side entries; it still
identified no venues and scored 0.0. Navigation diagnostics are evaluator-only.
Run `python -m benchmark.venue_meetup.exploration.junction_smoke` for the dedicated
physical junction/recovery check. The earlier prototype record below is preserved.

The `codex/better-embodied-exploration` branch adds opt-in
`--protocol exploration --walk`. Read `benchmark/venue_meetup/exploration/README.md`
before running it. It removes the global venue directory/navigation cues, adds
separately visible nameplate/entrance marker props and private discovery memory,
and supports free notebook updates alongside local movement/other paid actions.
Reported locations can guide a local journey; saving a note never resolves a
hidden global route. The default targeted and explicit legacy modes are preserved.
Source preflight: `python -m benchmark.venue_meetup.exploration.smoke --grid-size 3`.
This is assisted-perception prototype geometry, not authored interiors/courtyards
or a calibrated image-only navigation benchmark. Full design: `better_emboded.md`.
Validation: 412 offline tests and 30 live 3x3 preflight checks passed. The completed
two-agent MiniMax exploration episode ran 60 ticks to closing, scored 0.0, and
identified no venues. It produced 120 model responses without recorded API errors,
44 delivered messages, and 26 notebook updates. See
`benchmark/venue_meetup/exploration/validation.md` for artifacts and interpretation.

## Targeted protocol update (2026-09-06)

The CLI now defaults to `--protocol targeted`: four individual information
sources, varied one/two private hard needs per agent, and independent multi-tick
actions on a shared 30-second clock. Default 17:30–18:00 is independent of the
decision safety cap. Travel costs 40 m/tick. No intermediate rewards/scores are
sent to policies. See the first section of `benchmark/venue_meetup/README.md`
and `benchmark/venue_meetup/targeted_plan.md` for exact semantics and tests.

Append `--protocol legacy` to historical commands below when reproducing old
full-inspection/fixed-turn results. The targeted scripted policy is observation-
only; the old `nav_smoke` policy remains a navigation diagnostic. `smoke_targeted`
checks the individual source masks and saves screenshots under `runs/`.

Final 2026-09-06 verification: 390 tests passed; all 32 individual 5x5 source
masks passed; scripted walk scored 1.0 in 41 ticks; final MiniMax-M3 walk scored
1.0 in 36 ticks (17:48, 12 minutes remaining), with 38 valid model responses.
The final case is under `runs/venue_meetup/targeted_v1_minimax_walk_seed7_final/`.
It includes `chat_log.md`, timestamped movement PNG/MP4, per-source screenshots,
model responses and terminal scores. The 30-minute budget is still a calibration
setting, not a proven difficulty tier.

This is the operational entry point for future agents working in
`D:\side_projects\SimWorld`. It makes the local Unreal backend and the Venue
Meetup benchmark repeatable without rediscovering the machine setup.

## What this repository contains

- `simworld/` is the Python client for the SimWorld UnrealCV environment.
- `benchmark/venue_meetup/` is a two-agent hidden-profile social benchmark:
  agents privately inspect different venue information, exchange relevant
  facts, and meet at the unique group-feasible venue.
- `station_quarter_medium_v1` and `riverside_market_large_v1` are deterministic
  Python-authored districts. Their routes, blocks, venues, and landmarks are
  described in the benchmark; `district_scene.py` renders building shells into
  the runtime scene.
- `busy_street_playtest_v0` is the dense single-block visual primitive;
  `connected_blocks_playtest_v0` joins three varied copies through two
  collision-aware pedestrian alleys and exposes 36 unique venue identities.
- `rosebank_grid_3x3_v0`, `rosebank_grid_5x5_v0`, and
  `rosebank_grid_7x7_v0` are one parameterized scale family: 9/25/49 blocks and
  4/8/12 balanced hidden-profile venues with the same Oxford/Tyrwhitt hierarchy.
- `rosebank_grid_9x9_v0` remains the maximum-size city playtest: 81 mixed-zone
  blocks, 37 alley axes, 36 venues, 6 landmarks, and a graph spanning
  approximately 684 m.
- `runs/` holds generated evaluation artifacts and is intentionally ignored by
  Git.

Read `benchmark/venue_meetup/notes.md` before changing task semantics and
`benchmark/venue_meetup/cleanup.md` before changing the district renderer or
layouts.

## Local Unreal setup

The Unreal backend is **outside the Git repository**:

```text
Executable:        D:\side_projects\simworld_ue\Windows\SimWorld.exe
Working directory: D:\side_projects\simworld_ue\Windows
UnrealCV endpoint: 127.0.0.1:9000
```

The Venue Meetup medium and large districts are runtime overlays authored for
the otherwise empty packaged map. Launch them with:

```text
/Game/Maps/empty.umap
```

Do not substitute `demo_1` or `demo_2` for a Venue Meetup live run just because
they look more like a finished city: their built-in geometry does not match the
authored venue coordinates or walk graph. Those maps are valid for the generic
profiling workflow in `benchmark/README.md`, not for the district templates.

## Start the backend

From PowerShell, start the package and retain the returned process object if
you plan to stop it afterwards:

```powershell
$simWorldUeRoot = 'D:\side_projects\simworld_ue\Windows'
$simWorldUe = Start-Process `
  -FilePath "$simWorldUeRoot\SimWorld.exe" `
  -ArgumentList '/Game/Maps/empty.umap' `
  -WorkingDirectory $simWorldUeRoot `
  -PassThru
```

Wait until the package is ready, then check the UnrealCV socket:

```powershell
Test-NetConnection 127.0.0.1 -Port 9000
```

`TcpTestSucceeded : True` means a live benchmark can connect. Start only one
backend per port. If this command fails, wait for UE to finish loading; if it
continues to fail, inspect the package's launch log before changing Python.

When the run is complete, stop **only the process started above**:

```powershell
Stop-Process -Id $simWorldUe.Id
```

If the PowerShell session that owns `$simWorldUe` has closed, first identify the
correct process with `Get-Process -Name SimWorld`, then stop the intended PID.

## Python environment

Use the repository virtual environment rather than assuming a globally active
Python installation:

```powershell
.\.venv\Scripts\python.exe --version
```

All following commands are run from `D:\side_projects\SimWorld`.

## Fast validation order

1. Validate deterministic scenario generation without Unreal:

   ```powershell
   .\.venv\Scripts\python.exe -m benchmark.venue_meetup.run_venue_eval `
     --dry-run --hidden-profile --info-partition spatial `
     --template-id station_quarter_medium_v1 --seeds 7 --num-agents 2
   ```

2. Run the focused test suite. Use an in-repository temporary directory; the
   default shared pytest temp/cache location has previously produced Windows
   permission errors:

   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests\venue_meetup -q `
     --basetemp D:\side_projects\SimWorld\runs\pytest_tmp
   ```

3. With Unreal running, perform a short physical traversal smoke. This checks
   the live renderer, actor lifecycle, graph-backed walk route, and UnrealCV
   connection; it is not a social-evaluation result:

   ```powershell
   .\.venv\Scripts\python.exe -m benchmark.venue_meetup.run_venue_eval `
     --template-id station_quarter_medium_v1 --seeds 7 --num-agents 2 `
     --policy nav_smoke --walk --max-steps 1 --speed 5000 `
     --resolution 640x360 --output-dir runs\venue_meetup\live_smoke
   ```

4. Run a real social episode separately. Teleport navigation is deliberate for
   the social reference condition; do not describe its movement as a physical
   navigation validation:

   ```powershell
   .\.venv\Scripts\python.exe -m benchmark.venue_meetup.run_venue_eval `
     --template-id station_quarter_medium_v1 --seeds 7 --num-agents 2 `
     --hidden-profile --info-partition spatial --policy scripted `
     --output-dir runs\venue_meetup\social_reference
   ```

5. Repeat either live command with `--template-id riverside_market_large_v1`
   to exercise the larger city-block layout. Begin with `nav_smoke`; it has a
   128-turn default budget for full episodes and is slower than the medium map.

For the compact connected-block playtest, regenerate the overview, alley, route,
mask, and coarse-map evidence with:

```powershell
.\.venv\Scripts\python.exe -m benchmark.venue_meetup.preview_connected_blocks
```

Then validate an end-to-end physical route and one venue identity per block:

```powershell
.\.venv\Scripts\python.exe -m benchmark.venue_meetup.run_venue_eval `
  --template-id connected_blocks_playtest_v0 --seeds 17 --num-agents 2 `
  --policy nav_smoke --walk --max-steps 1 --speed 1000 `
  --resolution 640x360 --output-dir runs\venue_meetup `
  --run-name connected_blocks_alley_walk

.\.venv\Scripts\python.exe -m benchmark.venue_meetup.smoke_busy_street `
  --template-id connected_blocks_playtest_v0 `
  --venue-id venue_green_awning_bistro `
  --venue-id venue_green_awning_bistro_2 `
  --venue-id venue_green_awning_bistro_3 `
  --output runs\venue_meetup\connected_blocks_three_venue_smoke.json
```

For the canonical scale family, first validate all three hidden-profile maps
offline and capture each live district:

```powershell
.\.venv\Scripts\python.exe -m benchmark.venue_meetup.run_venue_eval `
  --dry-run --small-eval --hidden-profile --num-agents 2 `
  --seeds 7 --ablation-matrix --run-name scaled_dry_matrix

foreach ($size in 3, 5, 7) {
  .\.venv\Scripts\python.exe -m benchmark.venue_meetup.preview_rosebank_grid `
    --grid-size $size
}
```

For the retained Rosebank-inspired 9x9 stress district, regenerate all visual
evidence, then run the opposite-gateway walk and three-class interaction smoke:

```powershell
.\.venv\Scripts\python.exe -m benchmark.venue_meetup.preview_rosebank_grid `
  --grid-size 9

.\.venv\Scripts\python.exe -m benchmark.venue_meetup.run_venue_eval `
  --template-id rosebank_grid_9x9_v0 --seeds 17 --num-agents 2 `
  --policy nav_smoke --walk --max-steps 1 --speed 1000 `
  --resolution 640x360 --output-dir runs\venue_meetup `
  --run-name rosebank_grid_9x9_walk

.\.venv\Scripts\python.exe -m benchmark.venue_meetup.smoke_busy_street `
  --template-id rosebank_grid_9x9_v0 `
  --venue-id venue_red_awning_bistro `
  --venue-id venue_g5_bookshop `
  --venue-id venue_f2_skyscraper_lobby `
  --output runs\venue_meetup\rosebank_grid_interaction_smoke.json
```

The 2026-09-05 scale-family preflight captured live overview, road, alley, mask,
coarse-map, and fitted overhead evidence for all three canonical tiers. Their
opposite-gateway walks all returned `NAVIGATE_OK` with zero replans. Planned
agent distances were 58.7/286.7 m (3x3), 122.0/426.0 m (5x5), and 198.0/502.0 m
(7x7). An all-venue interaction sweep returned `INSPECT_OK` for every one of the
4 + 8 + 12 candidates; the minimum object-mask count was 6,731 pixels against
the 50-pixel threshold. Evidence lives under
`runs/city_landmark_redesign/rosebank_grid_<N>x<N>/`, with walk and inspection
reports under `runs/venue_meetup/`.

The 2026-09-05 live walk passed with `NAVIGATE_OK` for both agents and zero
replans: 286.7 m planned from the west gateway and 590.7 m from the east. The
three interaction targets all returned `INSPECT_OK`. Generated screenshots and
the 1,400 px coarse map live under
`runs/city_landmark_redesign/rosebank_grid_9x9/`.
The road-equipped preview additionally writes the centered 1,200 x 1,200
`rosebank_grid_9x9_district_top_down.png` frame.
The subsequent road-equipped walk passed the same two routes with
`NAVIGATE_OK`, zero replans, and an episode score of 1.0.

For a VLM run, use `--policy minimax` and configure provider credentials in the
environment. Never pass secrets on the command line or commit them.

## Inspect results and recordings

Each evaluation writes a self-contained case beneath:

```text
runs/venue_meetup/<run-name>/<template>/<scenario>/<ablation>/
```

Important files are `run_manifest.json`, `summary.json`, `metadata.json`,
`trajectory.json`, `trajectory_minimap.png`, `trajectory_minimap.mp4`,
`social_metrics.json`, and (when requested) per-agent MP4 files. The trajectory
minimap artifacts are generated automatically after each live episode from
evaluator-only measured movement traces; solid paths are physical movement and
dashed paths are abstracted teleports. Add `--save-video` to an evaluation
command to record cameras. Use `--cinematic` only when intentionally collecting
a slower, denser walking clip.

Agent observations include a deterministic shop-closing clock. The default is
`18:00` with one simulated minute per synchronized action turn; the episode
start is derived from `max_steps`, and the deadline coincides with the normal
turn limit. Use `--shops-close-at` and `--action-minutes` only for explicit
timing variants. Initial/final clock states are retained in case metadata and
per-turn states are retained in the trajectory and minimap replay.

Render a top-down trajectory after a run with:

```powershell
.\.venv\Scripts\python.exe -m benchmark.venue_meetup.render_trajectory `
  --run-dir <absolute case directory>
```

Add `--map-only` to inspect just the authored layout.

## Runtime constraints worth preserving

- Hidden-profile generation supports exactly **two agents**. Do not claim
  three-agent hidden-profile support.
- `NAVIGATE` teleports by default. `--walk` is the physical, graph-backed mode;
  report navigation and social outcomes separately.
- The visible districts currently use packaged building shells inside authored
  block footprints. The base map remains the empty packaged ground plane.
- Do not use catalogue road assets (`BP_Road_C` / `BP_Road1_C`) in this packaged
  empty-map renderer. They are catalogued but unavailable/incompatible in the
  installed package and previously caused a UE crash when spawned.
- `rosebank_roads.py` is the supported fallback: it plans 152 non-colliding
  visual actors from three measured, known-stable blueprints. They provide 20
  carriageways, 40 sidewalks, 12 center markings, and 80 Oxford/Tyrwhitt zebra
  bars. Do not replace them with `BP_Road1` without a separately re-authored UE
  package and live crash preflight.
- `DistrictSceneRenderer` intentionally uses raw UnrealCV spawning with
  collision disabled. `Communicator.spawn_object` enables collision by default
  and is appropriate for venues, interactive props, and the Rosebank planner's
  explicitly clearance-checked massing. Generic decorative district shells
  remain non-colliding.
- Keep the Rosebank physical smoke at `--speed 1000`. At 5,000 cm/s the packaged
  controller can overshoot short graph waypoints and trigger a false stall even
  on a clear street.
- Large scenes use bounded UnrealCV request batches once the static actor count
  reaches 96. Preserve the sequential compatibility path for small templates
  and test adapters.
- The `GEN_BP_` actor prefix is required so scene reset removes all generated
  actors. Preserve that naming convention.
- The packaged humanoid blueprint may register multiple FusionCam sensors in
  reverse spawn order. `SceneBuilder` matches cameras to pawns by live spatial
  proximity after spawning; do not restore an index-only camera assumption.

## Current implementation status

The current playtest stack includes the four-entry dense block, three-block
alley district, the canonical 3x3/5x5/7x7 scale family, and the retained
Rosebank-inspired 9x9 stress district. They share unique interactive venues,
graph-backed walking, alley-clear frontage placement, and a visible road
hierarchy. Verify the current branch and working tree before making further
edits:

```powershell
git status --short
git log -1 --oneline
```

The next substantive visual upgrade is a custom-authored UE street kit with
materials, curbs, traffic signals, and vehicle lanes. It needs a re-authoring
pass for coordinate alignment and live physics rather than the incompatible
packaged `BP_Road1` blueprint.
