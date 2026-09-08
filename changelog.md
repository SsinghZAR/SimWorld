# Embodied environment iteration log

## 2026-09-08 — time-box and baseline

- Started: 11:02 UTC / 13:02 SAST. Hard stop: 14:02 UTC / 16:02 SAST (three hours).
- Orchestrator: primary assistant. All implementation code is delegated to GPT-6 Astra, low reasoning, in sequential sessions with exclusive write ownership.
- Baseline commit: `00b22f3` on `codex/better-embodied-exploration`; worktree initially clean.
- Baseline case: `runs/venue_meetup/exploration_junction_v2_minimax_seed7/rosebank_grid_3x3_v0/rosebank_grid_3x3_v0_targeted_seed_7_n2/main/`.
- Evidence: 120 decisions, no named discoveries or visible information sources, score 0; 24 blocked local moves, a likely head-on pawn deadlock lasting about 8.5 simulated minutes, 30 messages, five invalid inspections, and limited exploration near candidate frontages.
- Fixed experimental semantics: two agents, paid communication (512 characters), hidden requirements/properties, visibility-gated private knowledge, local agent-chosen navigation, final-only scoring. Do not turn a successful diagnostic into a social-evaluation claim.
- Intended sequence: private factual history and named action contract; bounded pedestrian handling; realistic frontage discovery and layout coverage; live preflights and model runs; inspect failures and make bounded evidence-led revisions.
- Acceptance: preserve privacy and timing tests; demonstrate collision-safe local movement and street-level access to each candidate's information; obtain model evidence on more than the tuning seed if time permits. A single win does not establish calibrated fairness. Stop and report remaining limitations by the hard deadline.

### Iteration 1 — planned

Add private factual action/message history, explicit named actions, and bounded local pedestrian avoidance without a global navigator or additional reward signal. Run focused offline tests before live validation. Layout and perception will be reviewed separately while this implementation is underway.

### Iteration 1 — implementation handoff (11:13 UTC)

- Astra Low completed the first coding session; 452 offline tests passed (20 new).
- Added private recent action receipts and older factual outcome counts; own sent messages now remain visible with delivery status. No partner-private history or global coordinates are exposed.
- Added named actions with numeric backward compatibility and paid rejection of unknown/conflicting action declarations. Constructor and serialized roundtrips are tested.
- Added deterministic local pedestrian passing within the already selected corridor. Narrow/unsafe passages remain blocked; no teleport, collision disabling, new branch choice, or global route is used. Extra distance is charged against the movement allowance.
- Review caught that the existing 250 cm waypoint tolerance would skip a 150 cm passing manoeuvre. Exploration bypass execution now temporarily tightens stopping/stride tolerances and restores them in `finally`; physical speed is unchanged.
- Live test started: `python -m benchmark.venue_meetup.exploration.pedestrian_smoke --output runs/venue_meetup/pedestrian_preflight_v3`. Result pending. The diagnostic starts at the recorded 71 cm head-on separation; it is not a social evaluation.
- Remaining risk: physical controller overshoot must be checked live. The pure bypass planner includes a conservative distance reserve.

### Iteration 1b — live feedback and corrective handoff (11:18 UTC)

- First live report (`pedestrian_preflight_v3`) failed acceptance although both agents progressed within two actions: one passed physically in tick 1, allowing the other to advance in tick 2. The selected-path checker incorrectly excluded an already-authorized junction connector; a normal move also overshot 40 m by 1 mm.
- Astra's corrective session added connector-aware measured-path checks and a 5 cm reserve on cap-length normal movement. Original failed artifacts were preserved.
- Parent independently ran the full suite: 454 tests passed. Second live report (`pedestrian_preflight_v3b`) still failed the strict physical movement cap: normal movement measured 40.02342 m despite the 5 cm reserve. Pedestrian passing itself worked.
- Next correction: use a conservative physics reserve and tighter stopping for cap-limited movement; retain strict raw-distance checks. Do not count either failed preflight as a passing validation.

### Iteration 1c — accepted checkpoint (11:22 UTC)

- Astra increased the physics reserve to 1 m and tightened stopping only for bypass/cap-limited local moves, restoring controller settings afterwards. Short endpoints remain unchanged.
- Parent's final full suite: 454 tests passed; whitespace check passed.
- Live `pedestrian_preflight_v3c/report.json`: passed. Both pawns progressed within two actions from the head-on placement; measured progress was 39.04 m and 35.46 m, with each action's measured path within the 40 m limit. Selected-route containment and controller restoration passed. No collision disabling or teleport was used during actions.
- This establishes the tested pedestrian-passing case, not social task success or a universal physical-distance guarantee.

### Iteration 2 — planned layout/perception work

Add a separately versioned balanced 3x3 exploration layout, preserving the old maps and scoring. Spread four venues across north/south frontages and both inspection zones. Make generic entrance detection distinct from name reading and source inspection; retain physical masks, front-face gates, occlusion and private memory. Add visible landmark labels and natural street-approach discovery checks. Validate the full entrance-to-source sequence before assessing model task success.
