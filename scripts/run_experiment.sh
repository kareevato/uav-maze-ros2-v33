#!/usr/bin/env bash
set +u
NAME=${1:?usage: run_experiment.sh NAME [static] [dynamic] [args]}
shift
STATIC=0; DYNAMIC=0; ARGS=()
for a in "$@"; do
  case "$a" in
    static) STATIC=1 ;;
    dynamic) DYNAMIC=1 ;;
    *) ARGS+=("$a") ;;
  esac
done
source /opt/ros/jazzy/setup.bash
source ~/ardu_ws/install/setup.bash
KEEP=${KEEP_SIM:-0}

cleanup() {
  pkill -INT -f "uav_maze_nav mission.launch.py" 2>/dev/null
  pkill -f obstacle_spawner 2>/dev/null
  sleep 3
  if [ "$KEEP" != "1" ]; then
    pkill -INT -f "uav_maze_nav sim.launch.py" 2>/dev/null
    sleep 5
    pkill -f "gz sim" 2>/dev/null; pkill -f arducopter 2>/dev/null; pkill -f rviz2 2>/dev/null
    pkill -f cartographer 2>/dev/null; pkill -f micro_ros_agent 2>/dev/null
    pkill -f parameter_bridge 2>/dev/null; pkill -f robot_state_publisher 2>/dev/null
    sleep 2
    for p in "ros2 launch" "launch.py" "gz sim" arducopter mavproxy cartographer rviz2 micro_ros_agent parameter_bridge robot_state_publisher "lib/uav_maze_nav/"; do
      pkill -9 -f -i "$p" 2>/dev/null
    done
    ros2 daemon stop >/dev/null 2>&1
    sleep 2
  fi
}

echo "=== $NAME: зупиняю попередню симуляцію (якщо була) ==="
cleanup
START=$(date +%s)
echo "=== $NAME: запуск симуляції ==="
ros2 launch uav_maze_nav sim.launch.py > /tmp/sim_${NAME}.log 2>&1 &
echo "=== $NAME: чекаю карту /map (до 5 хв) ==="
if ! timeout 300 bash -c 'until timeout 25 ros2 topic echo /map --once >/dev/null 2>&1; do sleep 3; done'; then
  echo "Карта не з'явилась. Див. /tmp/sim_${NAME}.log"; cleanup; exit 1
fi
sleep 5

echo "=== $NAME: місія ==="
ros2 launch uav_maze_nav mission.launch.py run_name:="$NAME" "${ARGS[@]}" > /tmp/mission_${NAME}.log 2>&1 &
sleep 8

if [ "$STATIC" = "1" ]; then
  echo "=== $NAME: ставлю статичну перешкоду (до зльоту) ==="
  ros2 run uav_maze_nav obstacle_spawner --ros-args -p mode:=static -p use_sim_time:=true > /tmp/static_${NAME}.log 2>&1
  grep -a "Spawned\|Error\|error" /tmp/static_${NAME}.log | head -3
fi
if [ "$DYNAMIC" = "1" ]; then
  echo "=== $NAME: динамічна перешкода з'явиться під час польоту до P1 ==="
  ros2 run uav_maze_nav obstacle_spawner --ros-args -p mode:=dynamic -p use_sim_time:=true > /tmp/dyn_${NAME}.log 2>&1 &
fi

SUMMARY=""
for _ in $(seq 1 600); do
  for f in ~/uav_runs/${NAME}_*/summary.json; do
    if [ -f "$f" ] && [ "$(stat -c %Y "$f")" -ge "$START" ]; then SUMMARY="$f"; fi
  done
  [ -n "$SUMMARY" ] && break
  sleep 2
done
sleep 3
cleanup
echo
echo "================ РЕЗУЛЬТАТ $NAME ================"
if [ -n "$SUMMARY" ]; then
  python3 - "$SUMMARY" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d.pop("per_point_initial_plans", None)
for k, v in d.items():
    print(f"{k:22s} {v}")
PY
  echo "Каталог: $(dirname "$SUMMARY")"
else
  echo "summary.json не з'явився. Лог місії: /tmp/mission_${NAME}.log"
fi
