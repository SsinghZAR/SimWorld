@AGENTS.md

# Claude notes for SimWorld / Venue Meetup

Supplements AGENTS.md. Read order for real work: `AGENT_HANDOFF.md` (current state,
2026-09-14) -> `PROJECT_HANDOFF.md` (UE launch, smoke commands, runtime constraints)
-> `benchmark/venue_meetup/exploration/README.md` (exploration contract).
`changelog.md` holds the 2026-09-08 iteration log; `better_emboded.md` the exploration design.
Do not duplicate those docs here; update them when behaviour changes.

## What this is / current goal

- Two-agent hidden-profile *social coordination* benchmark in an Unreal (UnrealCV) city:
  private hard requirements, per-source inspection, paid chat, physical meetup before
  shops close. The thing being measured is information gathering + coordination,
  **not** route memory or locomotion. Navigation must not become a confounder.
- Active experiment: `--protocol exploration --walk` on `rosebank_grid_3x3_exploration_v1`
  (9 blocks, 4 candidate venues). Default CLI protocol is still `targeted`; `legacy`
  reproduces pre-Sept runs.
- Branch lineage: `exp/inital` -> `exp/venue-meetup-poc-contract` (targeted baseline,
  `16c46a3`) -> `codex/better-embodied-exploration` (current, pushed at `d5612de`).

## Run / test (Windows, PowerShell, from repo root)

- Python: always `.\.venv\Scripts\python.exe` (pytest is installed there).
- Offline suite (538 passing at last handoff):
  `.\.venv\Scripts\python.exe -m pytest tests\venue_meetup -q --basetemp D:\side_projects\SimWorld\runs\pytest_tmp`
  Without `--basetemp` the shared Windows temp dir throws permission errors (not test failures).
- Lint config: `.flake8` (google docstrings, E501 ignored) + pre-commit (isort, flake8
  max-line 127). `git diff --check` before committing.
- UE backend launch/stop, dry runs, smokes and the current exploration MiniMax command
  are in `PROJECT_HANDOFF.md`. Backend: `D:\side_projects\simworld_ue\Windows\SimWorld.exe`
  `/Game/Maps/empty.umap`, UnrealCV on 127.0.0.1:9000. Stop only the PID you started.
- No-model physical check for destination travel:
  `python -m benchmark.venue_meetup.exploration.destination_smoke --all-venues --output runs/venue_meetup/<name>`
  (also `smoke`, `frontage_smoke`, `junction_smoke`, `pedestrian_smoke` in that package).
- Timing flags: `--starts-at` (default 17:30), `--tick-count`, `--tick-interval`;
  `--max-steps` is only a decision safety cap, not simulated time.

## MiniMax (the project's LLM/VLM backend)

- Key read from env var `MINIMAX_API_KEY` (or `MINIMAX`) in the git-ignored repo-root `.env`,
  loaded by `simworld/llm/base_llm.py` via python-dotenv. Check presence only; never print,
  log, or put it in commands/artifacts/commits.
- The user has explicitly and repeatedly approved sending simulation camera frames,
  agent observations and chat to MiniMax for evaluation runs. Don't stall on it; still
  say when a run will call the API, since live runs cost money/time.
- Comparison settings used so far: `MiniMax-M3`, `--reasoning disabled`, `--max-tokens 8192`,
  temperature 0, `--resolution 640x360 --vision-max-width 640`, `--speed 1000`, seeds 31 and 7.
- `--reasoning enabled` is rejected by the API (only `adaptive`/`disabled`). Adaptive calls
  can take ~55 s and occasionally return no usable JSON; the runner then saves
  `policy_failure.json` as incomplete. Never score those as agent failures.
- MiniMax invents trait names in structured `shared_facts`, so exact-claim metrics mark
  most claims unsupported even when prose is correct. Known open issue.

## User preferences and conventions

- One writer in the working tree at a time. Do not take control of the desktop/PC UI;
  use CLIs. Keep run artifacts in ignored `runs/`.
- Proportional validation. Prefer behaviour-level tests; the user asked to prune
  redundant, over-specific, private-state and tautological tests. Test oracles must not
  reuse production predicates.
- Code quality: split monoliths into a pure deterministic planner + thin UE adapter;
  reject refactors that merely move code or add wrapper/re-export layers.
- For scene/visual work: build and show small primitives first (one street wall ->
  mixed-use row -> one block -> connected blocks -> grid), with screenshots, before scaling.
  Density must create real navigation structure (occlusion, continuous street walls,
  landmarks for relative positioning, real-city references like Rosebank), not just looks.
- Benchmark design rules the user set: communication is a separate paid action (one
  action per agent decision); time is the only cost; no intermediate rewards, scores or
  strategy hints at runtime (not RL); final score only; rules must be explained in the
  system prompt, generated from the same config the env uses; 512-char message limit.
- Report physical/navigation diagnostics separately from social results. Don't
  overclaim: two seeds are not calibration; co-location at a failing venue is not success.
- Time-boxed iteration requests mean a hard stop: shut down UE and wait for instructions.
- User typically wants validated work committed and pushed; confirm before pushing.

## Key decisions (and rejected alternatives)

- Frontages are not through-traffic: public walk graph (sidewalk/crossing/bridge/spawn)
  plus per-venue target-only approach leaf; every edge carries an explicit polyline.
  Runtime collision-avoidance fallback was rejected as masking bad authored topology.
- Teleport `NAVIGATE` is the controlled social condition; `--walk` is physical.
- Targeted protocol: 4 sources per venue (hours 1 tick, access 2, services 2, meeting
  area 3), 30 s ticks, 40 m/tick travel, independent busy states, evidence/messages
  arrive on completion. Communicate-while-moving was offered and rejected.
- Exploration first removed destination routing entirely; that made route memory a
  confound and scores collapsed. Current compromise: discovery stays local/visibility-gated,
  but nameplate-identified or chat-shared venues become private `NAVIGATE` destinations with
  paid physical travel. Do not restore a global directory, make travel free, loosen hard
  requirements or add rewards to force wins.
- Rosebank grids: one parameterized generator (3x3/5x5/7x7 -> 4/8/12 venues); 9x9 kept as
  36-venue stress map. Hidden-profile generator supports exactly 2 agents and 4/8/12 venues.

## Status / open work

- Latest (2026-09-08): seed 31 scored 1.0, seed 7 scored 0.25 (met, failed capacity).
  Details and next steps in `AGENT_HANDOFF.md`.
- 2026-09-20: progression report and slide evidence pack built under `runs/reports/`
  (`venue_meetup_progression_review_20260920.md`, `venue_meetup_slide_evidence_20260920.zip`).
  Ignored, local only.
- Open: more matched seeds; separate requirement-tracking vs discovery vs physical
  failures; information-respecting reference policy and deadline calibration before
  scaling maps; structured-claim vocabulary; coarse-map image is not sent to the model
  (text/path only); 3-agent hidden profiles; causal uptake metric (current one is an
  arrival proxy); Sphinx docs build unverified.

## Gotchas

- Packaged UnrealCV is old: `spawn_cube` is unsupported and calling it kills the socket.
  Use verified packaged blueprints only (roads come from `rosebank_roads.py`).
- Repeated preview connections can leave the UnrealCV stream stale; restart the backend.
  A second client cannot read poses while a run owns the stream.
- Humanoid AI controller keeps camera yaw separate from actor yaw; sync camera to actor
  heading after facing changes, or inspections see the wrong street (zero mask pixels).
- Camera resolution set per agent is reset when the next humanoid spawns; apply
  resolutions after all agents exist (symptom: one agent at 640x480).
- Spawned decorative props can still block pawns even after `collision false`; keep
  dressing off walk corridors. Asset bboxes are ~10-15% wider than rendered facades.
- Walk arrival tolerance must land inside the venue meeting region (~350 cm), and early
  arrival must not shorten the quoted travel duration.
- Legacy `building_obstacles` (700 cm clearance) block frontage approaches; exploration
  uses measured oriented boxes with a 50 cm margin. Keep legacy planner unchanged.
- Simulator heading 0 deg = east; prompts must label the compass explicitly.
- Shared "access" source covers both unobstructed approach and step-free access; models
  have conflated them into an invented step-free requirement.
- Old "steps" and new 30 s ticks are not comparable across runs.
- Git worktrees have no `.venv`; run the suite from the main checkout.
- Large-scene resets: ~90 s with batched UnrealCV requests (minutes without).
