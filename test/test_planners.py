import math

import numpy as np
import pytest

from uav_maze_nav.core.grid import CostParams, GridMap, build_costmap
from uav_maze_nav.core.planners import ALGORITHMS, GridPlanner, SQRT2

PLAIN = CostParams(safe_margin=0.0, soft_band=0.0, smoothing_extra=0.0, unknown_cost=1.0)


def costmap(data, params=PLAIN, res=1.0):
    return build_costmap(GridMap(np.asarray(data, dtype=np.int16), res, 0.0, 0.0), params)


def empty(n=10):
    return costmap(np.zeros((n, n)))


def test_dijkstra_is_variant_33_algorithm():
    p = GridPlanner.from_code("D")
    assert p.name == "Dijkstra" and p.neighbors == 8 and p.weight == 0.0
    assert p.heuristic_name == "none"


@pytest.mark.parametrize("code", ["A", "B", "C", "D"])
def test_all_table10_algorithms_find_path(code):
    res = GridPlanner.from_code(code).plan(empty(), (0, 0), (9, 9))
    assert res.found and res.cells[0] == (0, 0) and res.cells[-1] == (9, 9)


def test_dijkstra_optimal_diagonal_cost():
    res = GridPlanner.from_code("D").plan(empty(), (0, 0), (5, 5))
    assert res.cost == pytest.approx(5 * SQRT2)
    assert len(res.cells) == 6


def test_four_neighbors_uses_only_orthogonal_moves():
    res = GridPlanner.from_code("A").plan(empty(), (0, 0), (3, 4))
    assert res.cost == pytest.approx(7.0)
    for (r0, c0), (r1, c1) in zip(res.cells, res.cells[1:]):
        assert abs(r1 - r0) + abs(c1 - c0) == 1


def test_dijkstra_and_astar_same_cost_astar_expands_less():
    data = np.zeros((30, 30))
    data[5:25, 15] = 100
    cm = costmap(data)
    d = GridPlanner.from_code("D").plan(cm, (15, 2), (15, 28))
    b = GridPlanner.from_code("B").plan(cm, (15, 2), (15, 28))
    c = GridPlanner.from_code("C").plan(cm, (15, 2), (15, 28))
    assert d.cost == pytest.approx(b.cost)
    assert b.expanded < d.expanded
    assert c.expanded <= b.expanded
    assert c.cost >= d.cost - 1e-9


def test_path_avoids_wall():
    data = np.zeros((10, 10))
    data[0:8, 5] = 100
    res = GridPlanner.from_code("D").plan(costmap(data), (0, 0), (0, 9))
    assert res.found
    assert all(data[r, c] == 0 for r, c in res.cells)
    assert any(r >= 8 for r, _ in res.cells)


def test_no_diagonal_through_obstacle_corner():
    data = np.zeros((3, 3))
    data[0, 1] = 100
    data[1, 0] = 100
    res = GridPlanner.from_code("D").plan(costmap(data), (0, 0), (1, 1))
    assert not res.found and res.reason == "no_path"


def test_goal_blocked_is_not_moved():
    data = np.zeros((10, 10))
    data[5, 5] = 100
    res = GridPlanner.from_code("D").plan(costmap(data), (0, 0), (5, 5))
    assert not res.found and res.reason == "goal_blocked"


def test_goal_out_of_map():
    res = GridPlanner.from_code("D").plan(empty(), (0, 0), (20, 3))
    assert not res.found and res.reason == "goal_out_of_map"


def test_start_out_of_map():
    res = GridPlanner.from_code("D").plan(empty(), (-1, 0), (3, 3))
    assert res.reason == "start_out_of_map"


def test_start_inside_margin_is_shifted_to_nearest_free():
    data = np.zeros((20, 20))
    data[10, 10] = 100
    cm = costmap(data, CostParams(safe_margin=1.6, soft_band=0.0, smoothing_extra=0.0))
    res = GridPlanner.from_code("D").plan(cm, (10, 11), (0, 0))
    assert res.found and res.start_shifted
    assert not cm.lethal[res.cells[0]]


def test_enclosed_goal_has_no_path():
    data = np.zeros((10, 10))
    data[3, 3:8] = 100
    data[7, 3:8] = 100
    data[3:8, 3] = 100
    data[3:8, 7] = 100
    res = GridPlanner.from_code("D").plan(costmap(data), (0, 0), (5, 5))
    assert not res.found and res.reason == "no_path"
    assert res.expanded > 0


def test_unknown_cells_avoided_when_cheaper_route_exists():
    data = np.zeros((11, 11))
    data[1:10, 5] = -1
    cm = costmap(data, CostParams(safe_margin=0.0, soft_band=0.0, unknown_cost=10.0))
    res = GridPlanner.from_code("D").plan(cm, (5, 0), (5, 10))
    assert res.found
    assert all(data[r, c] != -1 for r, c in res.cells)


def test_invalid_planner_configuration():
    with pytest.raises(ValueError):
        GridPlanner(neighbors=6)
    with pytest.raises(ValueError):
        GridPlanner(heuristic="chebyshev")
    with pytest.raises(KeyError):
        GridPlanner.from_code("Z")


def test_max_expansions_limit():
    res = GridPlanner.from_code("D").plan(empty(50), (0, 0), (49, 49), max_expansions=10)
    assert not res.found and res.reason == "max_expansions"


def test_algorithms_table_matches_methodology():
    assert ALGORITHMS["C"]["weight"] == 1.5
    assert ALGORITHMS["A"]["neighbors"] == 4
    assert math.isclose(ALGORITHMS["D"]["weight"], 0.0)
