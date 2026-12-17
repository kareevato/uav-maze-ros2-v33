import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from std_srvs.srv import Trigger
import tf2_ros

from ardupilot_msgs.srv import ArmMotors, ModeSwitch, Takeoff

from uav_maze_nav.ros_utils import lookup_pose


class AxisTest(Node):
    def __init__(self):
        super().__init__("axis_test", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(TwistStamped, "/ap/v1/cmd_vel", 10)

    def call(self, srv_type, name, req, timeout=10.0):
        cli = self.create_client(srv_type, name)
        if not cli.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"service {name} not available")
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        return fut.result()

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def pose(self):
        for _ in range(100):
            p = lookup_pose(self.tf_buffer, "map", "base_link")
            if p is not None:
                return p
            self.spin_for(0.1)
        raise RuntimeError("no TF map->base_link")

    def send(self, frame, vx, vy, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            m = TwistStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = frame
            m.twist.linear.x = float(vx)
            m.twist.linear.y = float(vy)
            self.pub.publish(m)
            self.spin_for(0.1)
        self.stop(2.0)

    def stop(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            m = TwistStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "base_link"
            self.pub.publish(m)
            self.spin_for(0.1)

    def measure(self, label, frame, vx, vy):
        p0 = self.pose()
        self.send(frame, vx, vy, 3.0)
        p1 = self.pose()
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        yaw = p0[3]
        fwd = math.cos(yaw) * dx + math.sin(yaw) * dy
        left = -math.sin(yaw) * dx + math.cos(yaw) * dy
        print(f"RESULT {label}: map dx={dx:+.2f} dy={dy:+.2f} | body forward={fwd:+.2f} "
              f"left={left:+.2f} | yaw={math.degrees(yaw):+.1f} deg", flush=True)


def main():
    rclpy.init()
    n = AxisTest()
    try:
        print("prearm:", n.call(Trigger, "/ap/v1/prearm_check", Trigger.Request()).success, flush=True)
        r = ModeSwitch.Request()
        r.mode = 4
        print("guided:", n.call(ModeSwitch, "/ap/v1/mode_switch", r).status, flush=True)
        a = ArmMotors.Request()
        a.arm = True
        print("arm:", n.call(ArmMotors, "/ap/v1/arm_motors", a).result, flush=True)
        t = Takeoff.Request()
        t.alt = 1.0
        print("takeoff:", n.call(Takeoff, "/ap/v1/experimental/takeoff", t).status, flush=True)
        n.spin_for(15.0)
        print("pose after takeoff:", [round(v, 2) for v in n.pose()], flush=True)
        n.measure("base_link +x (forward 0.3)", "base_link", 0.3, 0.0)
        n.measure("base_link +y (left 0.3)", "base_link", 0.0, 0.3)
        n.measure("map +x (0.3)", "map", 0.3, 0.0)
        n.measure("map +y (0.3)", "map", 0.0, 0.3)
    finally:
        r = ModeSwitch.Request()
        r.mode = 9
        try:
            print("land:", n.call(ModeSwitch, "/ap/v1/mode_switch", r).status, flush=True)
        except Exception as exc:
            print("land failed:", exc)
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
