from enum import Enum
import json
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TwistStamped
from std_msgs.msg import String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros

from ardupilot_msgs.srv import ArmMotors, ModeSwitch, Takeoff

from uav_maze_nav.core.control import FollowerParams, PathFollower, altitude_command, world_to_body
from uav_maze_nav.core.mission import MissionProgress, compute_targets
from uav_maze_nav.ros_utils import SENSOR_QOS, json_msg, lookup_pose, to_float_list, yaw_from_quaternion

try:
    from ardupilot_msgs.msg import Status as ApStatus
except ImportError:
    ApStatus = None

COPTER_GUIDED = 4
COPTER_LAND = 9


class State(Enum):
    WAIT_READY = "WAIT_READY"
    SET_GUIDED = "SET_GUIDED"
    ARM = "ARM"
    TAKEOFF = "TAKEOFF"
    CLIMB = "CLIMB"
    REQUEST_PLAN = "REQUEST_PLAN"
    WAIT_PLAN = "WAIT_PLAN"
    FOLLOW = "FOLLOW"
    BLOCKED = "BLOCKED"
    HOLD = "HOLD"
    LANDING = "LANDING"
    FAILSAFE = "FAILSAFE"
    DONE = "DONE"


AIRBORNE_STATES = {State.CLIMB, State.REQUEST_PLAN, State.WAIT_PLAN, State.FOLLOW,
                   State.BLOCKED, State.HOLD}


class MissionNode(Node):
    def __init__(self):
        super().__init__("mission_node")
        dp = self.declare_parameter
        dp("route_dx", [5.2, 6.4, 8.2, 7.0, 4.6])
        dp("route_dy", [-1.4, -0.4, 0.5, 1.4, 0.8])
        dp("offset_sign", -1.0)
        dp("route_frame", "enu")
        dp("takeoff_altitude", 1.0)
        dp("map_frame", "map")
        dp("base_frame", "base_link")
        dp("max_speed", 0.7)
        dp("min_speed", 0.1)
        dp("approach_gain", 0.8)
        dp("lookahead", 0.5)
        dp("turn_slowdown_dist", 1.2)
        dp("turn_min_factor", 0.3)
        dp("max_accel", 0.6)
        dp("clearance_slow", 0.9)
        dp("clearance_critical", 0.4)
        dp("goal_tolerance", 0.2)
        dp("hold_time", 1.0)
        dp("front_stop_distance", 0.45)
        dp("braking_decel", 0.5)
        dp("control_rate", 20.0)
        dp("ready_timeout", 180.0)
        dp("takeoff_timeout", 40.0)
        dp("plan_timeout", 15.0)
        dp("point_timeout", 150.0)
        dp("mission_timeout", 900.0)
        dp("landing_timeout", 40.0)
        dp("ap_prefix", "/ap/v1")
        dp("altitude_correction", False)
        dp("cmd_frame", "map")

        gp = lambda n: self.get_parameter(n).value
        self.p = {n: gp(n) for n in [
            "offset_sign", "route_frame", "takeoff_altitude", "map_frame", "base_frame", "hold_time",
            "front_stop_distance", "braking_decel", "control_rate", "ready_timeout", "takeoff_timeout",
            "plan_timeout", "point_timeout", "mission_timeout", "landing_timeout", "cmd_frame",
            "altitude_correction"]}
        self.route_dx = to_float_list(gp("route_dx"))
        self.route_dy = to_float_list(gp("route_dy"))
        self.follower = PathFollower(FollowerParams(
            max_speed=float(gp("max_speed")), min_speed=float(gp("min_speed")),
            approach_gain=float(gp("approach_gain")), lookahead=float(gp("lookahead")),
            turn_slowdown_dist=float(gp("turn_slowdown_dist")),
            turn_min_factor=float(gp("turn_min_factor")), max_accel=float(gp("max_accel")),
            clearance_slow=float(gp("clearance_slow")),
            clearance_critical=float(gp("clearance_critical")),
            goal_tolerance=float(gp("goal_tolerance"))))

        ap = str(gp("ap_prefix")).rstrip("/")
        self.cli_prearm = self.create_client(Trigger, f"{ap}/prearm_check")
        self.cli_mode = self.create_client(ModeSwitch, f"{ap}/mode_switch")
        self.cli_arm = self.create_client(ArmMotors, f"{ap}/arm_motors")
        self.cli_takeoff = self.create_client(Takeoff, f"{ap}/experimental/takeoff")
        self.cmd_pub = self.create_publisher(TwistStamped, f"{ap}/cmd_vel", 10)
        self.create_subscription(PoseStamped, f"{ap}/pose/filtered", self.on_ap_pose, SENSOR_QOS)
        if ApStatus is not None:
            self.create_subscription(ApStatus, f"{ap}/status", self.on_status, 10)

        self.goal_pub = self.create_publisher(String, "/nav/goal", 10)
        self.replan_pub = self.create_publisher(String, "/nav/replan_request", 10)
        self.events_pub = self.create_publisher(String, "/nav/events", 50)
        self.markers_pub = self.create_publisher(MarkerArray, "/nav/targets", 1)
        self.create_subscription(String, "/nav/plan_info", self.on_plan_info, 10)
        self.create_subscription(String, "/nav/path_blocked", self.on_path_blocked, 10)
        self.create_subscription(String, "/nav/safety", self.on_safety, 10)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.state = State.WAIT_READY
        self.state_since = time.monotonic()
        self.start_time = time.monotonic()
        self.pending = None
        self.retries = 0
        self.safety = {"min": None, "sectors": [], "stale": ["scan", "map", "pose"]}
        self.armed = None
        self.enu_yaw = None
        self.ap_z = None
        self.ground_z = None
        self.progress = None
        self.goal_id = 0
        self.new_path = None
        self.blocked_flag = False
        self.point_started = None
        self.hold_until = None
        self.last_request = 0.0
        self.last_tick = time.monotonic()
        self.finished = False
        self.land_sent = False
        self.land_announced = False
        self.obstacle_stops = 0
        self.last_wait_log = 0.0
        self.success = False
        self.fail_reason = ""

        self.create_timer(1.0 / float(self.p["control_rate"]), self.tick)
        self.create_timer(1.0, lambda: self.progress is not None and self.publish_markers())
        self.get_logger().info(
            f"Mission node started: {len(self.route_dx)} points, max_speed={self.follower.p.max_speed} m/s")

    def event(self, name, **data):
        payload = {"event": name, "state": self.state.value, "t": time.time(), **data}
        self.events_pub.publish(json_msg(payload))
        self.get_logger().info(f"[event] {name} {data if data else ''}")

    def set_state(self, state):
        if state != self.state:
            self.get_logger().info(f"State: {self.state.value} -> {state.value}")
            self.state = state
            self.state_since = time.monotonic()
            self.pending = None
            self.retries = 0

    def in_state_for(self) -> float:
        return time.monotonic() - self.state_since

    def send_velocity(self, vx=0.0, vy=0.0, vz=0.0):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.p["cmd_frame"]
        msg.twist.linear.x = float(vx)
        msg.twist.linear.y = float(vy)
        msg.twist.linear.z = float(vz)
        self.cmd_pub.publish(msg)

    def altitude_hold(self):
        if not self.p["altitude_correction"] or self.ap_z is None or self.ground_z is None:
            return 0.0
        return altitude_command(self.ap_z, self.ground_z + float(self.p["takeoff_altitude"]))

    def send_world_velocity(self, vx, vy, pose):
        vz = self.altitude_hold()
        if self.p["cmd_frame"] == "base_link":
            bx, by = world_to_body(vx, vy, pose[3])
            self.send_velocity(bx, -by, vz)
            return
        rot = 0.0 if self.enu_yaw is None else self.enu_yaw - pose[3]
        c, s = math.cos(rot), math.sin(rot)
        self.send_velocity(c * vx - s * vy, s * vx + c * vy, vz)

    def hover(self, pose):
        self.follower.reset_velocity()
        self.send_velocity(0.0, 0.0, self.altitude_hold())

    def fail(self, reason):
        if self.state in (State.FAILSAFE, State.DONE):
            self.get_logger().error(f"Failure during failsafe: {reason}")
            self.finish(False)
            return
        self.fail_reason = reason
        self.get_logger().error(f"FAILSAFE: {reason}")
        self.event("failsafe", reason=reason)
        self.set_state(State.FAILSAFE)

    def service_step(self, client, request, on_success, check, name, max_retries=5):
        if self.pending is None:
            if not client.service_is_ready():
                if self.in_state_for() > 10.0:
                    self.fail(f"service_unavailable:{name}")
                return
            self.pending = client.call_async(request)
            self.pending_time = time.monotonic()
            return
        if not self.pending.done():
            if time.monotonic() - self.pending_time > 5.0:
                self.pending = None
                self.retries += 1
            return
        result = self.pending.result()
        self.pending = None
        if result is not None and check(result):
            on_success()
        else:
            self.retries += 1
            self.get_logger().warn(f"{name} failed (attempt {self.retries})")
            if self.retries >= max_retries:
                self.fail(f"service_failed:{name}")

    def on_status(self, msg):
        armed = getattr(msg, "armed", None)
        if armed is None:
            return
        if self.armed and not armed and self.state in AIRBORNE_STATES:
            self.event("unexpected_disarm")
            self.fail("unexpected_disarm")
        self.armed = bool(armed)

    def on_ap_pose(self, msg):
        self.enu_yaw = yaw_from_quaternion(msg.pose.orientation)
        self.ap_z = msg.pose.position.z

    def on_safety(self, msg):
        self.safety = json.loads(msg.data)

    def on_plan_info(self, msg):
        info = json.loads(msg.data)
        if self.progress is None or info.get("goal_id") != self.goal_id:
            return
        if info.get("found"):
            self.new_path = info
        elif info.get("error") in ("goal_blocked", "goal_out_of_map"):
            self.last_plan_error = (f"{info['error']}: point {self.progress.index + 1} "
                                    f"{self.progress.current} - change the route in config "
                                    f"and note it in the report")
            self.get_logger().warning(self.last_plan_error)
        else:
            self.get_logger().warn(f"No path yet: {info.get('error')}")

    def on_path_blocked(self, msg):
        info = json.loads(msg.data)
        if info.get("goal_id") == self.goal_id and self.state == State.FOLLOW:
            self.blocked_flag = True

    def tick(self):
        now = time.monotonic()
        dt = now - self.last_tick
        self.last_tick = now
        if self.state == State.DONE:
            return
        pose = lookup_pose(self.tf_buffer, self.p["map_frame"], self.p["base_frame"])

        if self.state in AIRBORNE_STATES:
            if now - self.start_time > float(self.p["mission_timeout"]):
                return self.fail("mission_timeout")
            stale = self.safety.get("stale", [])
            if "pose" in stale or "scan" in stale or pose is None:
                return self.fail(f"critical_data_lost:{stale}")

        handler = getattr(self, f"st_{self.state.value.lower()}")
        handler(pose, dt)

    def st_wait_ready(self, pose, dt):
        services = all(c.service_is_ready() for c in
                       (self.cli_prearm, self.cli_mode, self.cli_arm, self.cli_takeoff))
        data_ok = pose is not None and not self.safety.get("stale") and self.ap_z is not None
        if self.in_state_for() > float(self.p["ready_timeout"]):
            self.fail(f"not_ready: services={services}, stale={self.safety.get('stale')}")
            return
        if not (services and data_ok):
            if time.monotonic() - self.last_wait_log > 5.0:
                self.last_wait_log = time.monotonic()
                self.get_logger().info(
                    f"Waiting: services={services}, pose={pose is not None}, stale={self.safety.get('stale')}")
            return
        if self.pending is None and time.monotonic() - self.last_request < 2.0:
            return

        def ok():
            self.ground_z = self.ap_z if self.ap_z is not None else 0.0
            self.event("system_ready")
            self.set_state(State.SET_GUIDED)

        if self.pending is None:
            self.last_request = time.monotonic()
        self.service_step(self.cli_prearm, Trigger.Request(), ok,
                          lambda r: r.success, "prearm_check", max_retries=10 ** 6)

    def st_set_guided(self, pose, dt):
        req = ModeSwitch.Request()
        req.mode = COPTER_GUIDED
        self.service_step(self.cli_mode, req, lambda: self.set_state(State.ARM),
                          lambda r: r.status, "mode_guided")

    def st_arm(self, pose, dt):
        req = ArmMotors.Request()
        req.arm = True

        def ok():
            self.armed = True
            self.event("armed")
            self.set_state(State.TAKEOFF)

        self.service_step(self.cli_arm, req, ok, lambda r: r.result, "arm")

    def st_takeoff(self, pose, dt):
        req = Takeoff.Request()
        req.alt = float(self.p["takeoff_altitude"])

        def ok():
            self.start_time = time.monotonic()
            self.event("takeoff_started", altitude=req.alt)
            self.set_state(State.CLIMB)

        self.service_step(self.cli_takeoff, req, ok, lambda r: r.status, "takeoff")

    def st_climb(self, pose, dt):
        height = (self.ap_z or 0.0) - self.ground_z
        if height >= 0.9 * float(self.p["takeoff_altitude"]):
            rotation = 0.0
            if self.p["route_frame"] == "enu":
                if self.enu_yaw is None:
                    self.fail("no_ardupilot_pose: cannot convert ENU route to map frame")
                    return
                rotation = pose[3] - self.enu_yaw
            targets = compute_targets(self.route_dx, self.route_dy, pose[0], pose[1],
                                      float(self.p["offset_sign"]), rotation)
            self.progress = MissionProgress(targets)
            self.publish_markers()
            self.event("takeoff_complete", start=[pose[0], pose[1]],
                       route_frame=self.p["route_frame"], rotation_deg=math.degrees(rotation),
                       targets=[[round(x, 3), round(y, 3)] for x, y in targets])
            self.set_state(State.REQUEST_PLAN)
        elif self.in_state_for() > float(self.p["takeoff_timeout"]):
            self.fail("takeoff_timeout")

    def st_request_plan(self, pose, dt):
        self.hover(pose)
        self.goal_id += 1
        self.new_path = None
        x, y = self.progress.current
        self.goal_pub.publish(json_msg({"id": self.goal_id, "index": self.progress.index,
                                        "x": x, "y": y, "reason": "new_goal"}))
        self.last_request = time.monotonic()
        if self.point_started is None:
            self.point_started = time.monotonic()
        self.set_state(State.WAIT_PLAN)

    def st_wait_plan(self, pose, dt):
        self.hover(pose)
        if self.new_path is not None:
            self.follower.set_path(self.new_path["points"])
            self.new_path = None
            self.blocked_flag = False
            self.set_state(State.FOLLOW)
            return
        if self.in_state_for() > float(self.p["plan_timeout"]):
            self.fail(getattr(self, "last_plan_error", "") or "no_path_timeout")
        elif time.monotonic() - self.last_request > 2.0:
            x, y = self.progress.current
            self.goal_pub.publish(json_msg({"id": self.goal_id, "index": self.progress.index,
                                            "x": x, "y": y, "reason": "retry"}))
            self.last_request = time.monotonic()

    def front_distance(self, vx_b, vy_b):
        sectors = self.safety.get("sectors") or []
        if not sectors or math.hypot(vx_b, vy_b) < 0.05:
            return math.inf
        n = len(sectors)
        angle = math.atan2(vy_b, vx_b) % (2 * math.pi)
        i = int(round(angle / (2 * math.pi / n))) % n
        vals = [sectors[j % n] for j in (i - 1, i, i + 1)]
        vals = [v for v in vals if v is not None]
        return min(vals, default=math.inf)

    def st_follow(self, pose, dt):
        if self.blocked_flag:
            self.blocked_flag = False
            self.event("stop_for_replan", reason="path_blocked", point=self.progress.index + 1)
            self.hover(pose)
            self.set_state(State.BLOCKED)
            return
        if self.new_path is not None:
            self.follower.set_path(self.new_path["points"])
            self.new_path = None
        if time.monotonic() - self.point_started > float(self.p["point_timeout"]):
            self.fail(f"point_timeout:{self.progress.index + 1}")
            return
        if self.follower.goal_reached(pose[:2]):
            self.hover(pose)
            elapsed = time.monotonic() - self.point_started
            res = self.progress.record_reached(pose[:2], elapsed)
            self.event("point_reached", point=res.index, target=list(res.target),
                       actual=[pose[0], pose[1]], error=res.error, time_s=elapsed)
            self.hold_until = time.monotonic() + float(self.p["hold_time"])
            self.set_state(State.HOLD)
            return
        lidar_min = self.safety.get("min")
        vx, vy, info = self.follower.compute(pose[:2], dt, lidar_min)
        bx, by = world_to_body(vx, vy, pose[3])
        front = self.front_distance(bx, by)
        if front < float(self.p["front_stop_distance"]):
            self.obstacle_stops += 1
            self.event("obstacle_stop", front=front, point=self.progress.index + 1)
            self.hover(pose)
            if self.obstacle_stops > 5:
                self.fail(f"repeated_obstacle_stops:{self.progress.index + 1}")
                return
            self.replan_pub.publish(json_msg({"reason": "lidar_obstacle"}))
            self.set_state(State.BLOCKED)
            return
        speed = math.hypot(vx, vy)
        if math.isfinite(front) and speed > 1e-6:
            allowed = math.sqrt(2.0 * float(self.p["braking_decel"])
                                * max(0.0, front - float(self.p["front_stop_distance"])))
            allowed = max(allowed, 0.1)
            if speed > allowed:
                k = allowed / speed
                vx, vy = vx * k, vy * k
                self.follower.prev_v = (vx, vy)
        self.send_world_velocity(vx, vy, pose)

    def st_blocked(self, pose, dt):
        self.hover(pose)
        if self.new_path is not None and self.in_state_for() > 0.5:
            self.event("resume", point=self.progress.index + 1)
            self.follower.set_path(self.new_path["points"])
            self.new_path = None
            self.blocked_flag = False
            self.set_state(State.FOLLOW)
        elif self.in_state_for() > float(self.p["plan_timeout"]):
            self.fail(getattr(self, "last_plan_error", "") or "no_path_after_block")
        elif self.in_state_for() > 3.0 and time.monotonic() - self.last_request > 3.0:
            x, y = self.progress.current
            self.goal_pub.publish(json_msg({"id": self.goal_id, "index": self.progress.index,
                                            "x": x, "y": y, "reason": "retry_after_block",
                                            "replan": True}))
            self.last_request = time.monotonic()

    def st_hold(self, pose, dt):
        self.hover(pose)
        if time.monotonic() < self.hold_until:
            return
        self.point_started = None
        self.obstacle_stops = 0
        self.last_plan_error = ""
        if self.progress.done:
            self.event("mission_points_completed")
            self.set_state(State.LANDING)
        else:
            self.set_state(State.REQUEST_PLAN)

    def land_step(self, pose, success):
        if not self.land_announced:
            self.land_announced = True
            self.event("landing_started")
        if not self.land_sent:
            req = ModeSwitch.Request()
            req.mode = COPTER_LAND

            def ok():
                self.land_sent = True
                self.land_sent_time = time.monotonic()

            self.send_velocity()
            self.service_step(self.cli_mode, req, ok, lambda r: r.status, "mode_land", max_retries=10)
            return
        landed = self.ap_z is not None and self.ground_z is not None and self.ap_z - self.ground_z < 0.15
        waited = time.monotonic() - self.land_sent_time
        if (landed and waited > 2.0) or self.armed is False or waited > float(self.p["landing_timeout"]):
            self.event("landed", timeout=not landed and self.armed is not False)
            self.finish(success)

    def st_landing(self, pose, dt):
        self.land_step(pose, True)

    def st_failsafe(self, pose, dt):
        if self.armed is None or self.ground_z is None:
            self.finish(False)
            return
        self.land_step(pose, False)

    def finish(self, success):
        if self.finished:
            return
        self.finished = True
        self.success = success
        self.goal_pub.publish(json_msg({"clear": True}))
        results = [] if self.progress is None else [r.__dict__ for r in self.progress.results]
        self.event("mission_finished", success=success, reason=self.fail_reason or "ok",
                   points=results)
        self.set_state(State.DONE)

    def publish_markers(self):
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for i, (x, y) in enumerate(self.progress.targets):
            for kind in (Marker.SPHERE, Marker.TEXT_VIEW_FACING):
                m = Marker()
                m.header.frame_id = self.p["map_frame"]
                m.header.stamp = stamp
                m.ns = "targets" if kind == Marker.SPHERE else "labels"
                m.id = i
                m.type = kind
                m.action = Marker.ADD
                m.pose.position.x = float(x)
                m.pose.position.y = float(y)
                m.pose.position.z = 0.3 if kind == Marker.SPHERE else 0.8
                m.pose.orientation.w = 1.0
                size = 0.4 if kind == Marker.SPHERE else 0.35
                m.scale.x = m.scale.y = m.scale.z = size
                m.color.r, m.color.g, m.color.b, m.color.a = (0.1, 0.4, 1.0, 0.9)
                if kind == Marker.TEXT_VIEW_FACING:
                    m.text = f"P{i + 1}"
                    m.color.r = m.color.g = m.color.b = 1.0
                arr.markers.append(m)
        self.markers_pub.publish(arr)


def main():
    rclpy.init()
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.send_velocity()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
