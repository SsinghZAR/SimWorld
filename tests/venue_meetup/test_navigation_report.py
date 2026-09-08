"""Post-run choice exposure counts must not confuse busy ticks with decisions."""

from benchmark.venue_meetup.exploration.navigation_report import summarize_navigation


def test_counts_actual_decisions_and_selected_local_actions_only():
    opening = {"affordance_id": "left", "direction": "left", "observation_basis": "visible_street_opening"}
    recovery = {"affordance_id": "back_to_road", "direction": "right", "observation_basis": "visible_nearby_pavement"}
    trajectory = [
        {"observations": {"a": {"local_moves": [opening, recovery]}, "b": {"local_moves": []}},
         "turns": {"a": {"choice": 6, "target_affordance_id": "left"}},
         "info": {"actions": {"a": {"result": "LOCAL_MOVE_OK"}}}},
        {"observations": {"a": {"local_moves": []}, "b": {"local_moves": [recovery]}},
         "turns": {"a": {"choice": 0}, "b": {"choice": 5, "target_affordance_id": "back_to_road"}},
         "info": {"actions": {"b": {"result": "LOCAL_MOVE_BLOCKED"}}}},
    ]
    result = summarize_navigation(trajectory)
    assert result["evaluator_only"]
    original_fields = {"decisions": 2, "no_options": 1, "one_option": 0,
                                     "multiple_options": 1, "multiple_directions": 1, "max_options": 2, "side_opening_choices": 1,
                                     "recovery_choices": 0, "successful_local_moves": 1, "blocked_local_moves": 0}
    assert {key: result['agents']['a'][key] for key in original_fields} == original_fields
    assert result['agents']['a']['total_actions'] == 2
    assert result['agents']['a']['waits'] == 1
    assert result["agents"]["b"]["decisions"] == 1
    assert result["agents"]["b"]["recovery_choices"] == 1
    assert result["agents"]["b"]["one_option"] == 1


def test_empty_episode_and_unknown_targets_do_not_fabricate_choices():
    assert summarize_navigation([])["agents"] == {}
    result = summarize_navigation([{"turns": {"a": {"choice": 6, "target_affordance_id": "unknown"}}}])
    assert result["agents"]["a"]["no_options"] == 1
    assert result["agents"]["a"]["side_opening_choices"] == 0
