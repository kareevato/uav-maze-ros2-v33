import numpy as np
import pytest

from uav_maze_nav.core import path_utils as pu
from uav_maze_nav.core.grid import GridMap


def test_count_moves():
    cells = [(0, 0), (0, 1), (1, 2), (2, 3), (3, 3)]
    assert pu.count_moves(cells) == (2, 2)


def test_remove_collinear():
    cells = [(0, 0), (0, 1), (0, 2), (1, 3), (2, 4)]
    assert pu.remove_collinear(cells) == [(0, 0), (0, 2), (2, 4)]


def test_smoothing_off_keeps_raw_path():
    cells = [(0, 0), (0, 1), (1, 2)]
    out, it = pu.smooth_path(cells, np.zeros((5, 5), bool), "off")
    assert out == cells and it == 0


def test_smoothing_shortcuts_free_space():
    blocked = np.zeros((10, 10), bool)
    cells = [(0, 0), (0, 1), (0, 2), (1, 3), (2, 4), (3, 4), (4, 4)]
    out, _ = pu.smooth_path(cells, blocked, "until_stable")
    assert out == [(0, 0), (4, 4)]


def test_smoothing_respects_obstacles():
    blocked = np.zeros((10, 10), bool)
    blocked[0:3, 2] = True
    cells = [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3), (2, 4), (1, 4), (0, 4)]
    for mode in ("once", "until_stable"):
        out, _ = pu.smooth_path(cells, blocked, mode)
        for a, b in zip(out, out[1:]):
            assert pu.segment_is_free(blocked, a, b)
        assert out[0] == cells[0] and out[-1] == cells[-1]


def test_unknown_smoothing_mode():
    with pytest.raises(ValueError):
        pu.smooth_path([(0, 0), (1, 1), (2, 2)], np.zeros((3, 3), bool), "fast")


def test_segment_is_free_outside_map():
    assert not pu.segment_is_free(np.zeros((3, 3), bool), (0, 0), (5, 5))


def test_path_length_and_turns():
    pts = [(0, 0), (3, 0), (3, 4), (3, 6)]
    assert pu.path_length(pts) == pytest.approx(9.0)
    assert pu.count_turns(pts) == 1
    assert pu.count_turns([(0, 0), (1, 0)]) == 0


def test_first_blocked_segment_detects_new_obstacle():
    g = GridMap(np.zeros((20, 20), dtype=np.int16), 0.1, 0.0, 0.0)
    lethal = np.zeros((20, 20), bool)
    pts = [(0.05, 0.05), (1.05, 0.05), (1.05, 1.05)]
    assert pu.first_blocked_segment(g, lethal, pts) is None
    lethal[5:8, 10] = True
    assert pu.first_blocked_segment(g, lethal, pts) == 1
    lethal[0, 5] = True
    assert pu.first_blocked_segment(g, lethal, pts) == 0


def test_first_blocked_segment_ignores_passed_segments():
    g = GridMap(np.zeros((20, 20), dtype=np.int16), 0.1, 0.0, 0.0)
    lethal = np.zeros((20, 20), bool)
    lethal[0, 5] = True
    pts = [(0.05, 0.05), (1.05, 0.05), (1.05, 1.05)]
    assert pu.first_blocked_segment(g, lethal, pts, start_index=1) is None


def test_first_blocked_segment_out_of_map():
    g = GridMap(np.zeros((10, 10), dtype=np.int16), 0.1, 0.0, 0.0)
    assert pu.first_blocked_segment(g, np.zeros((10, 10), bool), [(0.05, 0.05), (5.0, 5.0)]) == 0


def test_remaining_path_skips_area_near_drone():
    pts = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]
    rest = pu.remaining_path(pts, (0.5, 0.1), skip=0.5)
    assert rest[0] == pytest.approx((1.0, 0.0))
    assert rest[-1] == (2.0, 2.0)
    rest = pu.remaining_path(pts, (1.8, 0.0), skip=0.5)
    assert rest[0] == pytest.approx((2.0, 0.3))
    assert pu.remaining_path(pts, (2.0, 1.9), skip=0.5) == []
    assert pu.remaining_path([(0, 0)], (0, 0)) == []


def test_drone_inside_margin_does_not_block_path():
    g = GridMap(np.zeros((30, 30), dtype=np.int16), 0.1, 0.0, 0.0)
    lethal = np.zeros((30, 30), bool)
    lethal[0:3, 0:3] = True
    pts = [(0.15, 0.15), (2.5, 0.15)]
    ahead = pu.remaining_path(pts, (0.15, 0.15), skip=0.5)
    assert pu.first_blocked_segment(g, lethal, ahead, 0) is None
