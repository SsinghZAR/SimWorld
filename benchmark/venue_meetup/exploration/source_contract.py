"""Static source coverage, with no venue values or action recommendations."""

from benchmark.venue_meetup.interactions import INTERACTION_KINDS

TRAIT_LABELS = {
    'open': 'opening status',
    'accessible': 'step-free access',
    'reachable': 'unobstructed approach',
    'food_drink': 'food/drink availability',
    'capacity': 'seating capacity',
    'shelter': 'covered/indoor shelter',
    'quiet': 'noise level',
    'uncrowded': 'crowding',
}


def source_legend():
    return 'Source coverage: ' + '; '.join(
        f'{kind.key} ({kind.label}): ' + ', '.join(TRAIT_LABELS[trait] for trait in kind.traits)
        for kind in INTERACTION_KINDS) + '.'
