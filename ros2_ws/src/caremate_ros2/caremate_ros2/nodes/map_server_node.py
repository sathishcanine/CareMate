"""Publishes the stored map (/map), the true world (/world_map) and route markers for RViz."""
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

from caremate_ros2.core.home_map import CLUTTER, RUG, WAYPOINTS, HomeMap
from caremate_ros2.ros_utils import LATCHED, grid_to_msg, run
from caremate_ros2.visualization.scene_3d import build_scene_3d


class MapServer(Node):
    def __init__(self):
        super().__init__("caremate_map_server")
        self.scenario = self.declare_parameter("scenario", "clear").value
        self.home = HomeMap(self.scenario)
        self.pub_map = self.create_publisher(OccupancyGrid, "/map", LATCHED)
        self.pub_world = self.create_publisher(OccupancyGrid, "/world_map", LATCHED)
        self.pub_markers = self.create_publisher(MarkerArray, "/caremate/route_markers", LATCHED)
        self.pub_scene = self.create_publisher(MarkerArray, "/caremate/scene_3d", LATCHED)
        self.publish_all()
        self.create_timer(2.0, self.publish_all)    # also re-sent for late RViz subscribers
        self.get_logger().info(f"scenario '{self.scenario}': stored map {self.home.stored.shape}, "
                               f"{0 if self.scenario == 'clear' else len(CLUTTER)} unmapped objects")

    def publish_all(self):
        now = self.get_clock().now().to_msg()
        self.pub_map.publish(grid_to_msg(self.home.stored, self.home.res, "map", now))
        self.pub_world.publish(grid_to_msg(self.home.world, self.home.res, "map", now))
        self.pub_markers.publish(self.markers(now))
        self.pub_scene.publish(build_scene_3d(self.home, now))

    def markers(self, stamp) -> MarkerArray:
        out = MarkerArray()

        def base(mid, mtype, ns):
            m = Marker()
            m.header.frame_id, m.header.stamp = "map", stamp
            m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
            m.pose.orientation.w = 1.0
            return m

        route = base(0, Marker.LINE_STRIP, "route")
        route.scale.x = 0.03
        route.color.r, route.color.g, route.color.b, route.color.a = 0.15, 0.15, 0.15, 0.8
        route.points = [Point(x=x, y=y, z=0.01) for _, x, y in WAYPOINTS]
        out.markers.append(route)

        for k, (name, x, y) in enumerate(WAYPOINTS[:-1]):
            txt = base(10 + k, Marker.TEXT_VIEW_FACING, "waypoints")
            txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = x, y + 0.25, 0.3
            txt.scale.z = 0.18
            txt.color.r = txt.color.g = txt.color.b = 0.1
            txt.color.a = 1.0
            txt.text = name
            out.markers.append(txt)

        rug = base(1, Marker.CUBE, "rug")
        rug.pose.position.x, rug.pose.position.y = (RUG[0] + RUG[2]) / 2, (RUG[1] + RUG[3]) / 2
        rug.scale.x, rug.scale.y, rug.scale.z = RUG[2] - RUG[0], RUG[3] - RUG[1], 0.005
        rug.color.r, rug.color.g, rug.color.b, rug.color.a = 0.96, 0.6, 0.3, 0.25
        out.markers.append(rug)

        if self.scenario == "obstructed":
            for k, (name, (x0, y0, x1, y1)) in enumerate(CLUTTER.items()):
                txt = base(50 + k, Marker.TEXT_VIEW_FACING, "clutter")
                txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = x1 + 0.1, y1 + 0.1, 0.3
                txt.scale.z = 0.15
                txt.color.r, txt.color.g, txt.color.b, txt.color.a = 0.85, 0.3, 0.1, 1.0
                txt.text = name
                out.markers.append(txt)
        return out


def main():
    run(MapServer)


if __name__ == "__main__":
    main()
