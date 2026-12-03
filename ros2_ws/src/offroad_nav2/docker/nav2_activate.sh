#!/usr/bin/env bash
# Finish a Nav2 bring-up that hung on a lost change_state response: configure/activate every node still behind.
# Usage: nav2_activate.sh [container]   (default nav_sim)
C=${1:-nav_sim}
docker exec "$C" bash -lc 'source /opt/ros/humble/setup.bash
for n in map_server planner_server controller_server behavior_server bt_navigator waypoint_follower velocity_smoother collision_monitor; do
  for try in 1 2 3; do
    s=$(timeout 10 ros2 lifecycle get /$n 2>/dev/null | cut -d" " -f1)
    [ -n "$s" ] && break
  done
  [ "$s" = unconfigured ] && timeout 20 ros2 lifecycle set /$n configure >/dev/null && s=inactive
  [ "$s" = inactive ] && timeout 20 ros2 lifecycle set /$n activate >/dev/null
  echo "$n: $(timeout 10 ros2 lifecycle get /$n 2>/dev/null)"
done'
