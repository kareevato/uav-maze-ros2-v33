# uav_maze_nav — автономне керування БПЛА в лабіринті

Курсовий проєкт з дисципліни «Програмно-апаратне забезпечення систем рухомих об'єктів».
Варіант 33: маршрут R05, алгоритм D (Dijkstra, 8 сусідів, h(n) = 0), безпечний
відступ 0,6 м, гранична швидкість 0,7 м/с, досліджуваний параметр — гранична
швидкість руху за маршрутом (0,5 / 0,7 / 0,9 м/с).

## Вимоги

- Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic
- ArduPilot SITL + `ardupilot_gz` (робочий простір `~/ardu_ws`)
- `ardupilot_ros` (Cartographer SLAM): `sudo apt install ros-jazzy-cartographer ros-jazzy-cartographer-ros`
- Python: numpy, matplotlib, pytest (`sudo apt install python3-numpy python3-matplotlib python3-pytest python3-pytest-cov`)

## Складання

```bash
cd ~/ardu_ws/src
git clone https://github.com/kareevato/uav-maze-ros2-v33.git uav_maze_nav
cd ~/ardu_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select uav_maze_nav --symlink-install
source install/setup.bash
```

## Запуск

Термінал 1 — симуляція (Gazebo + ArduPilot SITL + Cartographer + RViz):

```bash
source ~/ardu_ws/install/setup.bash
ros2 launch uav_maze_nav sim.launch.py
```

Термінал 2 — після появи карти в RViz (≈30 с) — система керування:

```bash
source ~/ardu_ws/install/setup.bash
ros2 launch uav_maze_nav mission.launch.py run_name:=T2
```

Місія виконується автоматично: перевірка готовності → GUIDED → arm → зліт →
проходження 5 точок → посадка. Зупинка: Ctrl+C у терміналі 2 (команди руху
обнуляються). Результати запуску зберігаються в `~/uav_runs/<run_name>_<час>/`.

Параметри, які можна змінити з командного рядка без правки коду:
`max_speed`, `safe_margin`, `goal_tolerance`, `smoothing`, `algorithm`,
`takeoff_altitude`. Решта — у `config/variant33.yaml`.

## Експерименти (розділ 9 методичних вказівок)

Кожен експеримент запускається однією командою: скрипт сам запускає симуляцію
і SLAM, чекає карту, ставить перешкоди, виконує місію, зберігає результати й
закриває симуляцію.

```bash
S=~/ardu_ws/src/uav_maze_nav/scripts/run_experiment.sh
$S T2                       # базовий політ без перешкод
$S T3 static                # статична перешкода на маршруті з T2 (до зльоту)
$S T4 dynamic               # перешкода з'являється за ~2 м перед дроном на шляху до P1
$S T5-1 max_speed:=0.5      # дослідження граничної швидкості
$S T5-2 max_speed:=0.7
$S T5-3 max_speed:=0.9
$S VIDEO static dynamic     # політ для відео з обома перешкодами
```

Перешкоди ставить вузол `obstacle_spawner` (коробка 0,3 × 0,3 × 2 м):
статична — на початковому шляху T2 на відстані 2,5 м від старту, динамічна —
на поточному шляху на відстані 2 м перед дроном після того, як він пролетів 1 м
до точки P1. Параметри: `along`, `ahead`, `trigger_point`, `lateral_offset`, `x`, `y`.

Діагностика напрямків команд швидкості ArduPilot: `ros2 run uav_maze_nav axis_test`.
У використаній версії ArduPilot кадр `base_link` інвертує бічну вісь, тому
команди надсилаються в кадрі `map` (ENU).

Зведення результатів:

```bash
python3 ~/ardu_ws/src/uav_maze_nav/scripts/analyze_runs.py ~/uav_runs/T5-* -o ~/uav_results
```

## Тести

```bash
cd ~/ardu_ws/src/uav_maze_nav
python3 -m pytest test -v
python3 -m pytest test --cov=uav_maze_nav.core --cov-report=term-missing   # покриття
```

Тести не потребують запуску симуляції (NFR-11): перевіряються планувальники
(усі алгоритми таблиці 10, заборона зрізання кутів, заблокована ціль, відсутність
шляху), карта вартостей, згладжування, формування швидкості, формули (3)–(8).

## Структура

```
uav_maze_nav/
├── config/variant33.yaml        параметри варіанта (NFR-2)
├── launch/sim.launch.py         симуляційне середовище
├── launch/mission.launch.py     вузли системи керування
├── uav_maze_nav/
│   ├── core/                    логіка без залежності від ROS (тестується окремо)
│   │   ├── grid.py              карта, формули (5)-(6), розширення перешкод
│   │   ├── planners.py          Dijkstra / A* / Weighted A* (таблиця 10)
│   │   ├── path_utils.py        згладжування, показники шляху, перевірка блокування
│   │   ├── control.py           формування швидкості (FR-7), pure pursuit
│   │   ├── mission.py           маршрут, формули (3)-(4), (8)
│   │   ├── safety.py            обробка LiDAR, тайм-аути
│   │   └── metrics.py           показники таблиці 7
│   ├── planner_node.py          Planner
│   ├── mission_node.py          Mission manager + Path follower (автомат станів)
│   ├── safety_monitor_node.py   Safety monitor
│   └── logger_node.py           Logger
├── scripts/analyze_runs.py      таблиця і графіки результатів
└── test/                        модульні тести (pytest)
```

## Теми ROS 2

| Тема | Тип | Хто публікує → хто отримує |
|---|---|---|
| `/map` | nav_msgs/OccupancyGrid | Cartographer → planner, safety, logger |
| `/scan` | sensor_msgs/LaserScan | Gazebo → safety, logger |
| TF `map → odom → base_link` | — | Cartographer, Gazebo → усі вузли |
| `/nav/goal` | std_msgs/String (JSON) | mission → planner |
| `/nav/path` | nav_msgs/Path | planner → RViz |
| `/nav/plan_info` | std_msgs/String (JSON) | planner → mission, logger |
| `/nav/path_blocked` | std_msgs/String (JSON) | planner → mission |
| `/nav/replan_request` | std_msgs/String (JSON) | mission → planner |
| `/nav/safety` | std_msgs/String (JSON) | safety → mission |
| `/nav/events` | std_msgs/String (JSON) | усі → logger |
| `/nav/inflated_map` | nav_msgs/OccupancyGrid | planner → RViz |
| `/nav/targets` | visualization_msgs/MarkerArray | mission → RViz |
| `/ap/v1/cmd_vel` | geometry_msgs/TwistStamped | mission → ArduPilot |
| `/ap/v1/mode_switch`, `/ap/v1/arm_motors`, `/ap/v1/experimental/takeoff`, `/ap/v1/prearm_check` | сервіси | mission → ArduPilot |
