#!/usr/bin/env python3

import argparse
import csv
import json
import os

COLUMNS = [
    ("run_name", "Запуск"),
    ("studied_value", "Гранична швидкість, м/с"),
    ("planned_length_m", "Довжина запланованого шляху, м"),
    ("actual_distance_m", "Фактично пройдена відстань, м"),
    ("planning_time_ms", "Час планування, мс"),
    ("expanded_cells", "Розгорнуті клітини, шт."),
    ("replans", "Перебудови маршруту, шт."),
    ("hv_moves", "Гориз./верт. переходи, шт."),
    ("diagonal_moves", "Діагональні переходи, шт."),
    ("turns", "Повороти маршруту, шт."),
    ("mission_time_s", "Час виконання місії, с"),
    ("min_lidar_m", "Мінімальна відстань, м"),
    ("max_point_error_m", "Макс. похибка точки, м"),
    ("margin_violations", "Порушення відступу, шт."),
    ("success", "Успішність"),
]


def fmt(v):
    if isinstance(v, bool):
        return "так" if v else "ні"
    if isinstance(v, float):
        return f"{v:.2f}".replace(".", ",")
    return "-" if v is None else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="каталоги запусків")
    ap.add_argument("-o", "--out", default=os.path.expanduser("~/uav_results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for d in args.runs:
        path = os.path.join(d, "summary.json")
        if not os.path.exists(path):
            print(f"skip {d}: no summary.json")
            continue
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        s["_dir"] = d
        rows.append(s)
    rows.sort(key=lambda r: (r.get("studied_value", 0), r.get("run_name", "")))
    if not rows:
        raise SystemExit("no runs found")

    with open(os.path.join(args.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([c for c, _ in COLUMNS])
        for r in rows:
            w.writerow([r.get(c) for c, _ in COLUMNS])

    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write("| Показник | " + " | ".join(r["run_name"] for r in rows) + " |\n")
        f.write("|---|" + "---|" * len(rows) + "\n")
        for c, title in COLUMNS[1:]:
            f.write(f"| {title} | " + " | ".join(fmt(r.get(c)) for r in rows) + " |\n")
    print(open(os.path.join(args.out, "results.md"), encoding="utf-8").read())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    speeds = [r["studied_value"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=150)
    panels = [("mission_time_s", "Час місії, с"), ("min_lidar_m", "Мінімальна відстань LiDAR, м"),
              ("actual_distance_m", "Пройдена відстань, м"), ("max_point_error_m", "Макс. похибка точки, м")]
    for ax, (key, title) in zip(axes.flat, panels):
        vals = [r.get(key) if r.get(key) is not None else float("nan") for r in rows]
        ax.plot(speeds, vals, "o-", color="tab:blue")
        if key == "min_lidar_m":
            margin = 0.6
            ax.axhline(margin, color="tab:red", ls="--", label=f"безпечний відступ {margin} м")
            ax.legend()
        ax.set_xlabel("Гранична швидкість, м/с")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "speed_effect.png"))

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    for r in rows:
        p = os.path.join(r["_dir"], "paths.json")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("trajectory"):
            xs, ys = zip(*data["trajectory"])
            ax.plot(xs, ys, lw=1.2, label=f"{r['run_name']} ({fmt(r['studied_value'])} м/с)")
        targets = data.get("targets", [])
    for i, (x, y) in enumerate(targets):
        ax.plot(x, y, "ko", ms=6)
        ax.annotate(f"P{i + 1}", (x, y), textcoords="offset points", xytext=(6, 6))
    ax.set_aspect("equal")
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "trajectories.png"))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
