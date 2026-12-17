import math

import numpy as np
import pytest

from uav_maze_nav.core.grid import CostParams, GridMap, build_costmap, clearance_map


def make_grid(rows=20, cols=20, res=0.1):
    return GridMap(np.zeros((rows, cols), dtype=np.int16), res, -1.0, -1.0)


def test_world_to_cell_formula_5_6():
    g = make_grid()
    assert g.world_to_cell(-1.0, -1.0) == (0, 0)
    assert g.world_to_cell(-0.95, -0.85) == (1, 0)
    assert g.world_to_cell(0.0, 0.0) == (10, 10)


def test_cell_to_world_is_cell_center():
    g = make_grid()
    x, y = g.cell_to_world(10, 10)
    assert x == pytest.approx(0.05)
    assert y == pytest.approx(0.05)
    assert g.world_to_cell(x, y) == (10, 10)


def test_from_flat_row_major():
    g = GridMap.from_flat([0, 100, -1, 0, 0, 0], 3, 2, 0.05, 0.0, 0.0)
    assert g.rows == 2 and g.cols == 3
    assert g.data[0, 1] == 100 and g.data[0, 2] == -1


def test_in_bounds():
    g = make_grid(5, 7)
    assert g.in_bounds(0, 0) and g.in_bounds(4, 6)
    assert not g.in_bounds(5, 0) and not g.in_bounds(0, -1)


def test_downsample_occupied_dominates():
    data = np.zeros((4, 4), dtype=np.int16)
    data[0, 0] = 100
    data[2:, 2:] = -1
    g = GridMap(data, 0.05, 0.0, 0.0).downsample(2)
    assert g.resolution == pytest.approx(0.1)
    assert g.data[0, 0] == 100
    assert g.data[1, 1] == -1
    assert g.data[0, 1] == 0


def test_downsample_factor_one_is_copy():
    g = make_grid()
    d = g.downsample(1)
    assert d.data is not g.data and np.array_equal(d.data, g.data)


def test_clearance_distance_to_obstacle_edge():
    occ = np.zeros((21, 21), dtype=bool)
    occ[10, 10] = True
    cl = clearance_map(occ, 0.1, 1.0)
    assert cl[10, 15] == pytest.approx(0.45)
    assert cl[10, 10] < 0


def test_inflation_uses_safe_margin():
    g = make_grid(41, 41)
    g.data[20, 20] = 100
    cm = build_costmap(g, CostParams(safe_margin=0.6, soft_band=0.0, smoothing_extra=0.0))
    assert cm.lethal[20, 26]
    assert not cm.lethal[20, 27]
    assert math.isinf(cm.cost[20, 20])


def test_unknown_cells_are_more_expensive():
    g = make_grid()
    g.data[:, 10:] = -1
    cm = build_costmap(g, CostParams(unknown_cost=2.0))
    assert cm.cost[5, 15] == pytest.approx(2.0)
    assert cm.cost[5, 5] == pytest.approx(1.0)
    assert not cm.lethal[5, 15]


def test_soft_band_penalty_decreases_with_distance():
    g = make_grid(41, 41)
    g.data[20, :] = 100
    cm = build_costmap(g, CostParams(safe_margin=0.3, soft_band=0.3, soft_penalty=2.0))
    near = cm.cost[24, 5]
    far = cm.cost[26, 5]
    assert near > far >= 1.0
    assert cm.cost[35, 5] == pytest.approx(1.0)


def test_smoothing_mask_is_wider_than_lethal():
    g = make_grid(41, 41)
    g.data[20, 20] = 100
    cm = build_costmap(g, CostParams(safe_margin=0.3, smoothing_extra=0.2))
    assert cm.lethal_smoothing.sum() > cm.lethal.sum()
    assert np.all(cm.lethal_smoothing[cm.lethal])


def test_expanded_to_include_pads_with_unknown():
    g = make_grid(10, 10, 0.1)
    e = g.expanded_to_include([(-3.0, 0.5)], margin=0.5)
    assert e.in_bounds(*e.world_to_cell(-3.0, 0.5))
    assert e.in_bounds(*e.world_to_cell(-3.4, 0.9))
    r, c = e.world_to_cell(-0.95, -0.95)
    assert e.data[r, c] == 0
    assert (e.data == -1).sum() == e.data.size - 100


def test_expanded_to_include_noop_when_inside():
    g = make_grid()
    assert g.expanded_to_include([(-0.5, -0.5)], margin=0.1) is g


def test_with_obstacles_marks_lidar_points():
    g = make_grid(20, 20, 0.1)
    out = g.with_obstacles([(-0.55, -0.55), (5.0, 5.0)])
    r, c = g.world_to_cell(-0.55, -0.55)
    assert out.data[r, c] == 100 and g.data[r, c] == 0
    assert (out.data == 100).sum() == 1
