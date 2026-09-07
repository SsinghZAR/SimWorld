# Junction/recovery update — 2026-09-07

## Change and scope

The original exploration run exposed zero multi-option route menus: 57 of 120
decisions had one straight-ahead option, and 63 had none. Side routes existed but
the centreline-only heading filter hid them until the agent turned. Off-route
poses also lost route assistance outside a 4.5 m band.

The updated local geometric perception aid considers the visible width of nearby
street openings, including bends. A short side-entry move stops at most 5 m into
the selected branch. Recovery offers direct movement to visible pavement within
20 m. Neither mechanism supplies a venue destination, an onward route, or a
global map. Occlusion, current-view, local-range, and stale-view checks remain.

Redundant straight sampling waypoints inside an edge are removed, while actual
graph nodes and bends remain. Forward movement can therefore use more of its
existing 40 m/tick allowance than the old 19 m sampling stops. This means the
comparison below is not a side-opening-only causal ablation.

## Model comparison

Both episodes used two agents, the 3x3 seed-7 instance, MiniMax-M3, physical
walking, 640x360 images, and the 17:30–18:00 simulated deadline. These are single
runs, not statistically calibrated difficulty estimates.

| Metric | Original exploration | Junction/recovery update |
| --- | --- | --- |
| Decisions | 120 | 120 |
| Decisions with no local options | 63 | 27 |
| Decisions with one local option | 57 | 25 |
| Decisions with multiple local options | 0 | 68 |
| Decisions with multiple direction categories | 0 | 66 |
| Maximum options for one agent at one decision | 1 | 4 |
| Selected side-opening entries | 0 | 6 |
| Successful selected side-opening entries | 0 | 6 |
| Selected recovery moves | 0 | 0 |
| Delivered messages | 44 | 30 |
| Named venue discoveries / successful inspections | 0 / 0 | 0 / 0 |
| Final meetup / score | No / 0.0 | No / 0.0 |

The new run had 120 model responses with no recorded provider/policy errors and
no artifact-generation errors. Agent 1 made five successful side entries and
travelled around a block; agent 0 made one. The replay is no longer simply two
straight trajectories. Both nevertheless failed to identify venue nameplates
or complete the meetup before closing. Recovery is functionally tested but was
not selected by the models in this episode.

Thus the original interface restriction has been reduced and the models used
some alternatives. This does not establish reliable city exploration, successful
task solving, or image-dependent reasoning. Source/entrance search, layout design,
and model behavior still need separate evaluation. Navigation diagnostics remain
evaluator-only; no runtime reward, score, or route recommendation was added.

## Verification and artifacts

- Release offline suite: 432 tests passed. Coverage includes multiple choices at
  the same crossroad pose, distinct selected endpoints, a visible bend, rear and
  occluded openings, range-limited recovery, stale-view handles, controller arrival
  tolerance, and the exact previously problematic junction/off-route positions.
- The standalone live junction diagnostic verifies ahead/left/right visibility
  and physical selection, plus recovery from the recorded off-route pose. It uses
  explicit evaluator-only pose placement, not a model solving the social task.
  Final result: all 8 checks passed.
- Source/memory compatibility: all 30 final checks passed, including free private
  reported-location memory and paid travel toward that note. The fixture now
  takes paid look actions when its first branch leaves no route in the current
  view, and settles the pawn/camera after diagnostic teleports. Initial fixture
  failures are retained in earlier reports; visibility thresholds were not relaxed.
- A final near-target guard was added after the model episode to exclude branch
  destinations already inside controller arrival tolerance. All six model-selected
  side entries actually moved; the guard is covered by release tests and live
  junction checks. The model run was not steered while executing.

Local ignored artifacts:

- `runs/venue_meetup/junction_openings_preflight_final/`: junction/recovery report
  and before/after camera images.
- `runs/venue_meetup/exploration_junction_v2_minimax_seed7/`: completed model run.
- `runs/venue_meetup/junction_v2_source_memory_settled/`: final source/memory checks.
- `runs/venue_meetup/exploration_minimax_3x3_seed7_final/`: preserved original run.

Model cases are nested under
`rosebank_grid_3x3_v0/rosebank_grid_3x3_v0_targeted_seed_7_n2/main/`.
Each now has `navigation_diagnostics.json` for the same post-run comparison,
alongside chat, raw observations/actions, discovery records, and movement PNG/MP4.
The updated observations identify `local_navigation_version: junction_openings_v2`.
