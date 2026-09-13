"""Physical graph routing authorized only by an already grounded destination."""

import math
from dataclasses import replace

from benchmark.venue_meetup.navigation import path_length, plan_layout_route
from benchmark.venue_meetup.timed_navigation import TimedRoute, route_chunks

from .corridors import project, simplify_straight

CONNECTOR_RANGE_CM = 2000.0


def connections_to_node(start, points, node_id, clear):
    """Attach to a nearby point of an authored path, then follow it to its node.

    points starts at node_id. This preserves bends between a local projection
    and the graph node; the only off-graph connector is <=20m and solid-clear.
    """
    for index, (a, b) in enumerate(zip(points, points[1:])):
        anchor = project(start, a, b)
        if math.dist(start, anchor) > CONNECTOR_RANGE_CM or not clear(start, anchor):
            continue
        prefix = [anchor, *reversed(points[:index + 1])]
        if all(clear(left, right) for left, right in zip([start, *prefix], prefix)):
            yield node_id, prefix


class KnownNavigator:
    def __init__(self, env):
        self.env = env
        self._cache_key = None
        self._layout = None

    def routing_layout(self):
        env = self.env
        key = (id(env.scenario), id(getattr(env, '_exploration_geometry', None)), id(env._obstacles))
        if self._cache_key != key:
            layout = env.scenario.layout
            if layout is None:
                raise ValueError('No authored route available.')
            clear = env.local_navigation.clear
            edges = tuple(edge for edge in layout.walk_edges if edge.enabled and all(
                clear(a, b) for a, b in zip(layout.edge_polyline(edge), layout.edge_polyline(edge)[1:])))
            self._layout = replace(layout, walk_edges=edges)
            self._cache_key = key
        return self._layout

    def plan(self, agent, destination):
        env = self.env
        venue = env.scenario.venue_by_id(destination.venue_id_internal)
        start = env._actor_xy(env.get_agent_state(agent).actor_name)
        end_node = env._frontage_node_id_for_venue(venue)
        if venue.region.contains(start):
            return TimedRoute(venue.venue_id, [[]], 0.0, end_node)
        clear = env.local_navigation.clear
        target = env._meeting_target(agent, venue)
        if not venue.region.contains(target):
            target = venue.region.center
        # A nearby grounded frontage needs no artificial out-and-back via a
        # graph node. This is the same bounded, solid-clear connector allowance.
        if math.dist(start, target) <= CONNECTOR_RANGE_CM and clear(start, target):
            return TimedRoute(venue.venue_id, route_chunks(start, [target], env.timing.travel_metres_per_tick * 100),
                              math.dist(start, target), end_node)
        layout = self.routing_layout()
        connections = []
        for edge in layout.walk_edges:
            points = layout.edge_polyline(edge)
            connections.extend(connections_to_node(start, points, edge.start_node_id, clear))
            connections.extend(connections_to_node(start, tuple(reversed(points)), edge.end_node_id, clear))
        for frontage in layout.frontages:
            node_id = frontage.approach_node_id or frontage.frontage_id
            points = (layout.node_by_id(node_id).position, *frontage.access_path)
            connections.extend(connections_to_node(start, points, node_id, clear))
        routes, best = {}, None
        for node_id, prefix in connections:
            if node_id not in routes:
                routes[node_id] = plan_layout_route(layout, node_id, venue_slot_id=venue.slot_id)
            route = routes[node_id]
            if route is None:
                continue
            points = list(simplify_straight([start, *prefix, *route.waypoints, *route.access_path, target]))[1:]
            if not all(clear(a, b) for a, b in zip([start, *points], points)):
                continue
            distance = path_length(start, points)
            if best is None or distance < best[0]:
                best = distance, points, route.end_node_id
        if best is None:
            raise ValueError('No clear nearby connection to the authored route.')
        distance, points, end_node = best
        return TimedRoute(venue.venue_id, route_chunks(start, points, env.timing.travel_metres_per_tick * 100),
                          distance, end_node)
