#!/usr/bin/env bash
set +u
source /opt/ros/jazzy/setup.bash 2>/dev/null
PKG=~/ardu_ws/src/uav_maze_nav
OUT=~/uav_results
rm -rf "$OUT"; mkdir -p "$OUT/all" "$OUT/T5" "$OUT/maps"

latest() { ls -dt ~/uav_runs/${1}_2* 2>/dev/null | head -1; }
RUNS=()
for n in T2 T3 T4 T5-1 T5-2 T5-3 T2_video VIDEO; do
  d=$(latest "$n"); [ -n "$d" ] && RUNS+=("$d") && cp "$d/map.png" "$OUT/maps/${n}.png" 2>/dev/null \
    && cp "$d/summary.json" "$OUT/maps/${n}_summary.json" 2>/dev/null
done
echo "Запуски: ${RUNS[*]}"
python3 "$PKG/scripts/analyze_runs.py" "${RUNS[@]}" -o "$OUT/all" > /dev/null 2>&1
T5=(); for n in T5-1 T5-2 T5-3; do d=$(latest "$n"); [ -n "$d" ] && T5+=("$d"); done
python3 "$PKG/scripts/analyze_runs.py" "${T5[@]}" -o "$OUT/T5"

cd "$PKG"
python3 -m pytest test -v > "$OUT/tests.txt" 2>&1
python3 -m pytest test --cov=uav_maze_nav.core --cov-report=term-missing > "$OUT/coverage.txt" 2>&1
tail -3 "$OUT/tests.txt"; grep -E "^TOTAL" "$OUT/coverage.txt"
cd ~ && rm -f uav_results.zip && zip -qr uav_results.zip uav_results && echo "Готово: ~/uav_results.zip ($(du -h ~/uav_results.zip | cut -f1))"
