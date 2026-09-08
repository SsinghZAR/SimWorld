"""Versioned balanced geometry; venue suitability never selects a site."""

from dataclasses import replace

from benchmark.venue_meetup.rosebank_grid import plan_rosebank_grid

TEMPLATE_ID = 'rosebank_grid_3x3_exploration_v1'


def exploration_plan():
    plan = plan_rosebank_grid(grid_size=3)
    assignments = (('A3', 'south', 0), ('A1', 'north', -1500),
                   ('C3', 'south', 1500), ('C1', 'north', 0))
    sites = []
    for site, (block, side, offset) in zip(plan.venue_sites, assignments):
        slug = f'exploration_{block.lower()}_{site.venue_type}'
        sites.append(replace(site, venue_id=f'venue_{slug}', slot_id=slug,
                             display_name=f'{block} {site.venue_type.replace("_", " ").title()}',
                             block_id=block, side=side, frontage_offset_cm=offset))
    return replace(plan, venue_sites=tuple(sites))


def build_exploration_scenario(seed=17):
    # Local import keeps template registration acyclic.
    from benchmark.venue_meetup.templates.rosebank_grid_playtest import (
        build_scenario_from_plan,
    )
    scenario = build_scenario_from_plan(exploration_plan(), template_id=TEMPLATE_ID, seed=seed)
    landmarks = [replace(item, visual_summary=item.visual_summary.removeprefix('West ').removeprefix('East '))
                 if item.landmark_id in ('landmark_clock_tower', 'landmark_civic_hall') else item
                 for item in scenario.landmarks]
    return replace(scenario, scenario_id=f'{TEMPLATE_ID}_seed_{seed}', landmarks=landmarks)
