"""Запуск одной из трёх версий явной схемы."""

import argparse
from pathlib import Path

import numpy as np
from mpi4py import MPI

from solver import serial, collective, neighbours


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["serial", "collective", "neighbours"])
    parser.add_argument("--n", type=int, default=800, help="Число интервалов по x")
    parser.add_argument("--steps", type=int, default=300000)
    parser.add_argument("--end", type=float, default=6.0)
    parser.add_argument("--output", type=Path, default=Path("solution.npz"))
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    if args.method == "serial" and comm.size != 1:
        parser.error("serial запускается одним процессом")
    comm.Barrier()
    start = MPI.Wtime()
    try:
        solve = {"serial": serial, "collective": collective, "neighbours": neighbours}[
            args.method
        ]
        result = solve(
            args.n,
            args.steps,
            args.end,
            **({} if args.method == "serial" else {"comm": comm}),
        )
    except ValueError as exc:
        if comm.rank == 0:
            print(f"Ошибка: {exc}")
        raise SystemExit(1)
    elapsed = comm.reduce(MPI.Wtime() - start, op=MPI.MAX, root=0)
    if comm.rank == 0:
        x, t, u = result
        np.savez_compressed(args.output, x=x, t=t, u=u)
        print(
            f"{args.method}: N={args.n}, M={args.steps}, p={comm.size}, time={elapsed:.6f}s, max|u|={np.max(abs(u[-1])):.6f}"
        )


if __name__ == "__main__":
    main()
