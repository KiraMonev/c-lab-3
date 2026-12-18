import csv
import random
import re
import subprocess
import matplotlib.pyplot as plt

POINT_COUNTS = [500, 1000, 3000]
PROC_COUNTS = [1, 2, 4, 6, 8, 12]
RUN_COUNT = 5

subprocess.run("wsl mpicc task3.c -lm -o task3", shell=True, check=True)


def make_input(count, filename):
    random.seed(42)
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"{count}\n")
        for _ in range(count):
            mass = random.uniform(1e10, 1e12)
            x = random.uniform(-1000.0, 1000.0)
            y = random.uniform(-1000.0, 1000.0)
            z = random.uniform(-1000.0, 1000.0)
            vx = random.uniform(-10.0, 10.0)
            vy = random.uniform(-10.0, 10.0)
            vz = random.uniform(-10.0, 10.0)
            f.write(f"{mass:.2e} {x:.2f} {y:.2f} {z:.2f} {vx:.2f} {vy:.2f} {vz:.2f}\n")


rows = []
series = {}

for n in POINT_COUNTS:
    filename = f"input_{n}.csv"
    print(f"\nТочек {n}:")
    make_input(n, filename)
    times_min, speedups, efficiencies = [], [], []
    base_time = None

    for p in PROC_COUNTS:
        times = []
        for _ in range(RUN_COUNT):
            cmd = f"wsl mpiexec --oversubscribe -n {p} ./task3 0.1 {filename} none"
            out = subprocess.check_output(cmd, shell=True, text=True, encoding="utf-8")
            times.append(float(re.search(r"Время:\s+([0-9.]+)", out).group(1)))

        avg_time = sum(times) / len(times)
        min_time = min(times)
        if p == 1:
            base_time = min_time

        speedup = base_time / min_time
        efficiency = speedup / p
        times_min.append(min_time)
        speedups.append(speedup)
        efficiencies.append(efficiency)
        rows.append([n, p, f"{avg_time:.6f}", f"{min_time:.6f}", f"{speedup:.3f}", f"{efficiency:.3f}"])
        print(f"Процессов {p:2d}, мин {min_time:.4f} с, среднее {avg_time:.4f} с, ускорение {speedup:.2f}x, эфф. {efficiency:.2f}")

    series[n] = (times_min, speedups, efficiencies)

with open("results_task3.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["points", "procs", "avg_time", "min_time", "speedup", "efficiency"])
    writer.writerows(rows)

plots = [
    ("task3_time.png", 0, "Время, сек", None),
    ("task3_speedup.png", 1, "Ускорение", "diag"),
    ("task3_efficiency.png", 2, "Эффективность", "one"),
]

for filename, idx, ylabel, ideal in plots:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n in POINT_COUNTS:
        ax.plot(PROC_COUNTS, series[n][idx], marker="o", linewidth=2, label=f"N = {n}")

    if ideal == "diag":
        ax.plot(PROC_COUNTS, PROC_COUNTS, "--", color="gray", label="Идеал")
    elif ideal == "one":
        ax.axhline(1.0, linestyle="--", color="gray", label="Идеал")

    ax.set_xlabel("Процессы", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(PROC_COUNTS)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
