import math
import time

import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
import tf2_ros

from uav_maze_nav.core import safety
from uav_maze_nav.ros_utils import MAP_QOS, SENSOR_QOS, json_msg, lookup_pose


class SafetyMonitorNode(Node):
    def __init__(self):
        super().__init__("safety_monitor_node")
        dp = self.declare_parameter
        dp("scan_topic", "/scan")
        dp("map_topic", "/map")
        dp("map_frame", "map")
        dp("base_frame", "base_link")
        dp("sector_count", 12)
        dp("scan_timeout", 1.0)
        dp("map_timeout", 5.0)
        dp("pose_timeout", 1.0)
        gp = lambda n: self.get_parameter(n).value
        self.map_frame = gp("map_frame")
        self.base_frame = gp("base_frame")
        self.sector_count = int(gp("sector_count"))
        self.timeouts = {"scan": float(gp("scan_timeout")), "map": float(gp("map_timeout")),
                         "pose": float(gp("pose_timeout"))}

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.create_subscription(LaserScan, gp("scan_topic"), self.on_scan, SENSOR_QOS)
        self.create_subscription(OccupancyGrid, gp("map_topic"), self.on_map, MAP_QOS)
        self.pub = self.create_publisher(String, "/nav/safety", 10)
        self.last_seen = {}
        self.scan_min = math.inf
        self.sectors = [math.inf] * self.sector_count
        self.create_timer(0.1, self.tick)

    def on_scan(self, msg: LaserScan):
        self.last_seen["scan"] = time.monotonic()
        if time.monotonic() - getattr(self, "_last_calc", 0.0) < 0.1:
            return
        self._last_calc = time.monotonic()
        self.scan_min = safety.lidar_min(msg.ranges, msg.range_min, msg.range_max)
        width = 2 * math.pi / self.sector_count
        self.sectors = [
            safety.sector_min(msg.ranges, msg.angle_min, msg.angle_increment, i * width,
                              width / 2, msg.range_min, msg.range_max)
            for i in range(self.sector_count)
        ]

    def on_map(self, _msg):
        self.last_seen["map"] = time.monotonic()

    def tick(self):
        if lookup_pose(self.tf_buffer, self.map_frame, self.base_frame) is not None:
            self.last_seen["pose"] = time.monotonic()
        stale = safety.stale_sources(self.last_seen, time.monotonic(), self.timeouts)
        fin = lambda v: round(v, 3) if math.isfinite(v) else None
        self.pub.publish(json_msg({
            "min": fin(self.scan_min),
            "sectors": [fin(v) for v in self.sectors],
            "stale": stale,
        }))


def main():
    rclpy.init()
    node = SafetyMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
