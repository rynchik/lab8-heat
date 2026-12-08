"""Полные параметры лекции, короткий прогрев и три измерения каждой версии."""

import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
from mpi4py import MPI

from solver import serial, collective, neighbours

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report"
N, STEPS, END, REPEATS = 800, 300000, 6.0, 3


def worker(method, n, steps, end, repeats):
    comm = MPI.COMM_WORLD
    solve = {"collective": collective, "neighbours": neighbours}[method]
    # 500 шагов с тем же tau, что в основном эксперименте.
    solve(n, 500, end * 500 / steps, comm=comm)
    samples, errors = [], []
    reference = np.load(REPORT / "solution.npz")["u"] if comm.rank == 0 else None
    for _ in range(repeats):
        comm.Barrier()
        start = MPI.Wtime()
        result = solve(n, steps, end, comm=comm)
        elapsed = comm.reduce(MPI.Wtime() - start, op=MPI.MAX, root=0)
        if comm.rank == 0:
            u = result[2]
            error = float(np.max(np.abs(u - reference)))
            np.testing.assert_allclose(u, reference, rtol=1e-10, atol=1e-12)
            samples.append(elapsed)
            errors.append(error)
    if comm.rank == 0:
        print(
            json.dumps(
                dict(
                    method=method,
                    processes=comm.size,
                    samples_s=samples,
                    mean_s=float(np.mean(samples)),
                    std_s=float(np.std(samples, ddof=1)),
                    max_absolute_error=max(errors),
                )
            )
        )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(
            sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), REPEATS
        )
        return
    REPORT.mkdir(exist_ok=True)
    env = os.environ.copy()
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        env[key] = "1"
    env.update(I_MPI_PIN="0", OMPI_MCA_rmaps_base_oversubscribe="1")
    raw_path = REPORT / "raw.json"
    if raw_path.exists():
        data = json.loads(raw_path.read_text(encoding="utf-8"))
        if (data["N"], data["steps"], data["end"], data["repeats"]) != (
            N,
            STEPS,
            END,
            REPEATS,
        ):
            raise ValueError("Параметры существующих замеров отличаются")
    else:
        data = dict(
            N=N,
            steps=STEPS,
            end=END,
            eps=10 ** (-1.5),
            repeats=REPEATS,
            warmup_steps=500,
            python=platform.python_version(),
            numpy=np.__version__,
            mpi=MPI.Get_library_version().strip(),
            platform=platform.platform(),
            logical_cpus=os.cpu_count(),
            thread_limits=1,
            mpi_pin=False,
            rows=[],
        )

    def save():
        raw_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if not any(r["method"] == "serial" for r in data["rows"]):
        serial(N, 500, END * 500 / STEPS)
        samples = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            x, t, u = serial(N, STEPS, END)
            samples.append(time.perf_counter() - start)
        np.savez_compressed(REPORT / "solution.npz", x=x, t=t, u=u)
        data["rows"].append(
            dict(
                method="serial",
                processes=1,
                samples_s=samples,
                mean_s=float(np.mean(samples)),
                std_s=float(np.std(samples, ddof=1)),
                max_absolute_error=0.0,
            )
        )
        save()
    for method in ["collective", "neighbours"]:
        for p in [2, 4, 8, 16]:
            if any(r["method"] == method and r["processes"] == p for r in data["rows"]):
                continue
            print(f"{method}, p={p}: {REPEATS} x {STEPS} steps", flush=True)
            completed = subprocess.run(
                [
                    os.environ.get("MPIEXEC", "mpiexec"),
                    "-n",
                    str(p),
                    sys.executable,
                    str(ROOT / "benchmark.py"),
                    "--worker",
                    method,
                    str(N),
                    str(STEPS),
                    str(END),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=3600,
            )
            data["rows"].append(json.loads(completed.stdout.strip().splitlines()[-1]))
            save()
    baseline = next(r["mean_s"] for r in data["rows"] if r["method"] == "serial")
    fields = [
        "method",
        "processes",
        "mean_s",
        "std_s",
        "speedup",
        "efficiency",
        "max_absolute_error",
    ]
    with (REPORT / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in data["rows"]:
            r["speedup"] = baseline / r["mean_s"]
            r["efficiency"] = r["speedup"] / r["processes"]
            writer.writerow(r)
    plot(data["rows"])


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    data = np.load(REPORT / "solution.npz")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for t, u in zip(data["t"], data["u"]):
        ax.plot(data["x"], u, label=f"t={t:g}")
    ax.set(
        xlabel="Координата x",
        ylabel="Решение u(x,t)",
        title="Нелинейная теплопроводность, N=800, M=300 000",
    )
    ax.grid(alpha=0.3)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(REPORT / "solution.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for name, label in [
        ("collective", "Scatterv/Gatherv"),
        ("neighbours", "Sendrecv, декартова цепочка"),
    ]:
        chosen = sorted(
            [r for r in rows if r["method"] == name], key=lambda r: r["processes"]
        )
        for ax, metric in zip(axes, ["mean_s", "speedup", "efficiency"]):
            ax.plot(
                [r["processes"] for r in chosen],
                [r[metric] for r in chosen],
                "o-",
                label=label,
            )
    baseline = next(r["mean_s"] for r in rows if r["method"] == "serial")
    axes[0].axhline(
        baseline, color="gray", linestyle="--", label="Последовательно, NumPy"
    )
    for ax, y in zip(axes, ["Время, с", "Ускорение Tseq/Tp", "Эффективность S/p"]):
        ax.set(xlabel="Число MPI-процессов", ylabel=y, xticks=[2, 4, 8, 16])
        ax.grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle("Полный расчёт до T=6, среднее трёх запусков")
    fig.tight_layout(rect=[0, 0.13, 1, 0.95])
    fig.savefig(REPORT / "performance.png", dpi=150)


if __name__ == "__main__":
    main()
