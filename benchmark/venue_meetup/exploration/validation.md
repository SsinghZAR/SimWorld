# Exploration prototype validation — 2026-09-07

## Functional checks

- Full Venue Meetup suite: **412 passed** in the final release run.
- Compilation and import-formatting checks passed.
- Feature mask/name uniqueness checked offline for 3x3, 5x5, and 7x7.
- Final live 3x3 preflight: **30/30 checks passed**. This includes both initial
  local moves, separate nameplate/entrance visibility at all four venues, all
  sixteen source inspections, turning away to hide sources, zero-time private
  reported-location memory, and one-tick local travel toward that reported note.
- A short scripted live episode completed all six configured ticks and wrote
  chat, discovery, screenshots, and movement PNG/MP4 without artifact errors.
  Its score was 0.0; this was a short mechanics smoke, not a solvability test.

The source preflight includes evaluator-only diagnostic teleport placements.
It validates interaction mechanics, not a model's ability to discover the venues.
The new mode has not yet had live full-source sweeps on 5x5/7x7.

## MiniMax episode

Two agents, 3x3, seed 7, physical walking, MiniMax-M3, 640x360 image input,
17:30 start and 18:00 closing, decision-round safety cap 100.

| Result | Value |
| --- | --- |
| Completed ticks | 60 |
| Final score | 0.0 |
| Meetup | No |
| Model responses | 120 |
| Recorded provider/policy errors | 0 |
| Delivered messages | 44 |
| Submitted notebook updates | 26 |
| Final notebook entries | Agent 0: 3; agent 1: 10 |
| Named venue discoveries / successful inspections | 0 / 0 |
| Successful local moves | 19 |
| Physically blocked local moves | 18 |
| Invalid local-move attempts | 1 |
| Artifact-generation errors | None |

The trace shows head-on pawn collision on the central route, repeated attempts,
and eventual separation after one agent turned and stepped aside. The agents
mostly continued along that corridor or made fine movements and exchanged
messages; they did not reach identifiable venue nameplates. Six per-agent generic
building-feature discovery events were recorded, not six identified venues.

This is an observed exploration failure, **not evidence of calibrated difficulty
or image-dependent reasoning**. Controls, better-authored entrance/search layouts,
and multiple seeds remain necessary. It also does not establish that a hidden
profile is unsolvable without communication.

An earlier pilot was stopped at tick 19 because the prompt did not define the
numeric heading convention and an agent interpreted 0 degrees as north. The
final run explicitly supplied compass labels and the engine convention (0 east,
90 north). The pilot is preserved as an incomplete diagnostic, not a benchmark
outcome. The final run was not steered during execution.

Post-run review added a guard against offering destinations already inside the
controller's arrival tolerance. The model run had no zero-distance
`LOCAL_MOVE_OK` events; the final unit/live checks include the guard. The palette
was also extended for more than 64 features, with offline 7x7 regression coverage;
this does not alter the 3x3 colors used in the model run.

## Local artifacts (ignored by Git)

- Final preflight: `runs/venue_meetup/exploration_final_preflight/`.
- Short scripted mechanics smoke: `runs/venue_meetup/exploration_scripted_live_v1/`.
- Completed MiniMax episode: `runs/venue_meetup/exploration_minimax_3x3_seed7_final/`.
- Interrupted compass pilot: `runs/venue_meetup/exploration_minimax_3x3_seed7_v1/`.

Each episode is nested under
`rosebank_grid_3x3_v0/rosebank_grid_3x3_v0_targeted_seed_7_n2/main/`.
The scenario ID identifies the shared hidden-profile instance; metadata identifies
the distinct `exploration_v1` protocol. `scenario_public.json` and the full coarse
map are historical evaluator exports, **not the exploration agent's observation**.
Actual agent input is retained in the model-response prompts and trajectory.

The complete MiniMax case includes `chat_log.md`, `trajectory_minimap.png`,
`trajectory_minimap.mp4`, per-tick camera screenshots, raw model responses,
`discovery.json`, and terminal scores. Legacy canonical-ID social metrics carry
an explicit warning because they are not calibrated to the new public names and
aliases; they must not be interpreted as an exact measure of sharing in this mode.
