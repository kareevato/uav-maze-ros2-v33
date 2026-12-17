import math

import pytest

from uav_maze_nav.core import safety
from uav_maze_nav.core.control import (FollowerParams, PathFollower, altitude_command,
                                       turn_angle, world_to_body)
from uav_maze_nav.core.metrics import DistanceAccumulator, RunSummary
from uav_maze_nav.core.mission import MissionProgress, compute_targets, point_error


def simulate(follower, pos, steps=2000, dt=0.05, lidar=None):
    speeds = []
    for _ in range(steps):
        if follower.goal_reached(pos):
            break
        vx, vy, _ = follower.compute(pos, dt, lidar)
        speeds.append(math.hypot(vx, vy))
        pos = (pos[0] + vx * dt, pos[1] + vy * dt)
    return pos, speeds


def test_targets_formula_3_4_variant33_route():
    dx = [4.6, 6.4, 8.2, 7.0, 4.6]
    dy = [-1.4, -0.4, 0.5, 1.4, 0.8]
    t = compute_targets(dx, dy, 1.0, 2.0)
    assert t[0] == pytest.approx((1.0 - 4.6, 2.0 + 1.4))
    assert t[4] == pytest.approx((1.0 - 4.6, 2.0 - 0.8))


def test_targets_sign_configurable():
    t = compute_targets([1, 2, 3, 4], [0, 0, 0, 0], 0.0, 0.0, sign=1.0)
    assert t[3] == (4.0, 0.0)


def test_route_validation():
    with pytest.raises(ValueError):
        compute_targets([1, 2, 3], [1, 2, 3], 0, 0)
    with pytest.raises(ValueError):
        compute_targets([1, 2, 3, 4], [1, 2, 3], 0, 0)


def test_point_error_formula_8():
    assert point_error((3.0, 4.0), (0.0, 0.0)) == pytest.approx(5.0)


def test_mission_progress_sequence():
    m = MissionProgress([(0, 0), (1, 1)])
    assert m.current == (0, 0) and not m.done
    r = m.record_reached((0.1, 0.0), 3.0)
    assert r.index == 1 and r.error == pytest.approx(0.1)
    m.record_reached((1, 1), 2.0)
    assert m.done and m.current is None and len(m.results) == 2


def test_world_to_body_rotation():
    bx, by = world_to_body(1.0, 0.0, math.pi / 2)
    assert bx == pytest.approx(0.0, abs=1e-9) and by == pytest.approx(-1.0)


def test_turn_angle():
    assert turn_angle((0, 0), (1, 0), (2, 0)) == pytest.approx(0.0)
    assert turn_angle((0, 0), (1, 0), (1, 1)) == pytest.approx(math.pi / 2)


def test_follower_reaches_goal_within_tolerance_and_speed_limit():
    p = FollowerParams(max_speed=0.7)
    f = PathFollower(p)
    f.set_path([(0, 0), (3, 0), (3, 3)])
    pos, speeds = simulate(f, (0.0, 0.0))
    assert f.goal_reached(pos)
    assert math.hypot(pos[0] - 3, pos[1] - 3) <= p.goal_tolerance
    assert max(speeds) <= p.max_speed + 1e-9


@pytest.mark.parametrize("vmax", [0.5, 0.7, 0.9])
def test_speed_never_exceeds_studied_limit(vmax):
    f = PathFollower(FollowerParams(max_speed=vmax))
    f.set_path([(0, 0), (5, 0), (5, 5), (0, 5)])
    _, speeds = simulate(f, (0.0, 0.0), steps=4000)
    assert max(speeds) <= vmax + 1e-9


def test_speed_reduced_near_goal_fr7():
    f = PathFollower(FollowerParams(max_speed=0.7, approach_gain=0.8))
    f.set_path([(0, 0), (10, 0)])
    q = (9.7, 0.0)
    f.segment = 0
    info = f.speed_limit(q, q, None)
    assert info["v"] == pytest.approx(0.8 * 0.3)


def test_speed_reduced_before_turn():
    f = PathFollower(FollowerParams(max_speed=0.8, turn_slowdown_dist=1.0, turn_min_factor=0.3))
    f.set_path([(0, 0), (5, 0), (5, 5)])
    far = f.speed_limit((1.0, 0.0), (1.0, 0.0), None)["v"]
    near = f.speed_limit((4.9, 0.0), (4.9, 0.0), None)["v"]
    assert far == pytest.approx(0.8)
    assert near < 0.4


def test_speed_reduced_near_obstacle():
    p = FollowerParams(max_speed=0.8, min_speed=0.1, clearance_slow=0.9, clearance_critical=0.4)
    f = PathFollower(p)
    f.set_path([(0, 0), (10, 0)])
    assert f.speed_limit((1, 0), (1, 0), 0.4)["v"] == pytest.approx(0.1)
    assert f.speed_limit((1, 0), (1, 0), 2.0)["v"] == pytest.approx(0.8)
    assert f.speed_limit((1, 0), (1, 0), math.inf)["v"] == pytest.approx(0.8)


def test_acceleration_limited():
    f = PathFollower(FollowerParams(max_speed=0.9, max_accel=0.5))
    f.set_path([(0, 0), (10, 0)])
    vx, vy, _ = f.compute((0.0, 0.0), 0.1)
    assert math.hypot(vx, vy) <= 0.05 + 1e-9


def test_follower_without_path_outputs_zero():
    f = PathFollower(FollowerParams())
    assert f.compute((0, 0), 0.05)[:2] == (0.0, 0.0)
    assert not f.goal_reached((0, 0))


def test_altitude_command_saturates():
    assert altitude_command(0.0, 5.0) == pytest.approx(0.5)
    assert altitude_command(1.0, 1.0) == pytest.approx(0.0)
    assert altitude_command(2.0, 1.0) == pytest.approx(-0.5)


def test_lidar_min_ignores_invalid_values():
    ranges = [math.inf, 0.05, 1.2, float("nan"), 0.8, 50.0]
    assert safety.lidar_min(ranges, 0.1, 30.0) == pytest.approx(0.8)
    assert math.isinf(safety.lidar_min([math.inf], 0.1, 30.0))


def test_sector_min():
    n = 360
    ranges = [5.0] * n
    ranges[0] = 0.5
    ranges[90] = 0.3
    inc = 2 * math.pi / n
    assert safety.sector_min(ranges, 0.0, inc, 0.0, 0.3, 0.1, 30) == pytest.approx(0.5)
    assert safety.sector_min(ranges, 0.0, inc, math.pi / 2, 0.3, 0.1, 30) == pytest.approx(0.3)
    assert safety.sector_min(ranges, -math.pi, inc, math.pi, 0.3, 0.1, 30) == pytest.approx(0.5)
    assert safety.sector_min(ranges, -math.pi, inc, 0.0, 0.3, 0.1, 30) == pytest.approx(5.0)


def test_stale_sources():
    stale = safety.stale_sources({"scan": 10.0, "map": 1.0}, 11.0, {"scan": 2, "map": 5, "pose": 1})
    assert stale == ["map", "pose"]


def test_distance_accumulator_ignores_jitter():
    d = DistanceAccumulator(min_step=0.01)
    d.update(0, 0)
    d.update(0.001, 0)
    d.update(3, 4)
    assert d.total == pytest.approx(5.0)


def test_run_summary_serializable():
    s = RunSummary(run_name="T2")
    d = s.to_dict()
    assert d["min_lidar_m"] is None and d["run_name"] == "T2"


def test_targets_rotation_between_enu_and_map():
    t = compute_targets([1, 1, 1, 1], [0, 0, 0, 0], 0.0, 0.0, sign=-1.0, rotation=math.pi / 2)
    assert t[0] == pytest.approx((0.0, -1.0), abs=1e-9)


def test_target_out_of_known_map_is_plannable_after_padding():
    import numpy as np
    from uav_maze_nav.core.grid import CostParams, GridMap, build_costmap
    from uav_maze_nav.core.planners import GridPlanner
    g = GridMap(np.zeros((20, 20), dtype=np.int16), 0.1, 0.0, 0.0)
    goal = (-3.0, 1.0)
    padded = g.expanded_to_include([goal], margin=1.0)
    cm = build_costmap(padded, CostParams())
    res = GridPlanner.from_code("D").plan(cm, padded.world_to_cell(1.0, 1.0), padded.world_to_cell(*goal))
    assert res.found
