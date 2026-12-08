"""Явная схема u_t = eps*u_xx + u*u_x + u^3 на [0,1]."""

import numpy as np
from mpi4py import MPI


def parameters(n, steps, end, eps, processes=1):
    if n < 2 or steps < 1 or processes > n - 1:
        raise ValueError("Нужны N>=2, M>=1 и не больше N-1 процессов")
    if not np.isfinite(end) or not np.isfinite(eps) or end <= 0 or eps <= 0:
        raise ValueError("T и eps должны быть положительными конечными числами")
    h, dt = 1.0 / n, end / steps
    diffusion = eps * dt / (h * h)
    if diffusion > 0.5:
        raise ValueError(f"Слишком большой шаг: eps*tau/h^2={diffusion:.6g}>0.5")
    return h, dt, diffusion


def initial(x):
    return np.sin(3 * np.pi * (x - 1 / 6))


def advance(halo, target, diffusion, advection, dt):
    center, left, right = halo[1:-1], halo[:-2], halo[2:]
    target[:] = (
        center
        + diffusion * (right - 2 * center + left)
        + advection * center * (right - left)
        + dt * center**3
    )


def partition(length, size):
    counts = np.full(size, length // size, dtype=np.int32)
    counts[: length % size] += 1
    offsets = np.zeros(size, dtype=np.int32)
    offsets[1:] = np.cumsum(counts[:-1])
    return counts, offsets


def serial(n=800, steps=300000, end=6.0, eps=10 ** (-1.5)):
    h, dt, diffusion = parameters(n, steps, end, eps)
    x = np.linspace(0, 1, n + 1)
    current, following = initial(x), np.empty(n + 1)
    current[0], current[-1] = -1, 1
    checkpoints = sorted(set([0, steps // 4, steps // 2, 3 * steps // 4, steps]))
    snapshots = [current.copy()]
    for step in range(1, steps + 1):
        advance(current, following[1:-1], diffusion, dt / (2 * h), dt)
        following[0], following[-1] = -1, 1
        current, following = following, current
        if step % 1000 == 0 or step == steps:
            if not np.isfinite(current).all():
                raise ValueError(f"Неконечное решение на шаге {step}")
        if step in checkpoints[1:]:
            snapshots.append(current.copy())
    return x, np.array(checkpoints) * dt, np.array(snapshots)


def collective(n=800, steps=300000, end=6.0, eps=10 ** (-1.5), comm=MPI.COMM_WORLD):
    """Каждый шаг: Scatterv блоков с ореолом и Gatherv нового слоя."""
    h, dt, diffusion = parameters(n, steps, end, eps, comm.size)
    counts, offsets = partition(n - 1, comm.size)
    halo_counts = counts + 2
    halo_offsets = np.zeros(comm.size, dtype=np.int32)
    halo_offsets[1:] = np.cumsum(halo_counts[:-1])
    halo = np.empty(int(counts[comm.rank]) + 2)
    local_next = np.empty(int(counts[comm.rank]))
    x = np.linspace(0, 1, n + 1) if comm.rank == 0 else None
    current = initial(x) if comm.rank == 0 else None
    packed = np.empty(int(halo_counts.sum())) if comm.rank == 0 else None
    if comm.rank == 0:
        current[0], current[-1] = -1, 1
    checkpoints = sorted(set([0, steps // 4, steps // 2, 3 * steps // 4, steps]))
    snapshots = [current.copy()] if comm.rank == 0 else None
    for step in range(1, steps + 1):
        if comm.rank == 0:
            # Копии ореолов занимают разные позиции sendbuf Scatterv.
            for rank in range(comm.size):
                first, count = int(offsets[rank]), int(halo_counts[rank])
                start = int(halo_offsets[rank])
                packed[start : start + count] = current[first : first + count]
        comm.Scatterv(
            [packed, halo_counts, halo_offsets, MPI.DOUBLE] if comm.rank == 0 else None,
            halo,
            root=0,
        )
        advance(halo, local_next, diffusion, dt / (2 * h), dt)
        comm.Gatherv(
            local_next,
            [current[1:-1], counts, offsets, MPI.DOUBLE] if comm.rank == 0 else None,
            root=0,
        )
        if step % 1000 == 0 or step == steps:
            finite = comm.bcast(
                bool(np.isfinite(current).all()) if comm.rank == 0 else None, root=0
            )
            if not finite:
                raise ValueError(f"Неконечное решение на шаге {step}")
        if comm.rank == 0 and step in checkpoints[1:]:
            snapshots.append(current.copy())
    if comm.rank == 0:
        return x, np.array(checkpoints) * dt, np.array(snapshots)
    return None


def neighbours(n=800, steps=300000, end=6.0, eps=10 ** (-1.5), comm=MPI.COMM_WORLD):
    """Один Scatterv, два соседних Sendrecv на шаг, сбор только контрольных слоёв."""
    h, dt, diffusion = parameters(n, steps, end, eps, comm.size)
    cart = comm.Create_cart([comm.size], periods=[False], reorder=True)
    try:
        world_group, cart_group = comm.Get_group(), cart.Get_group()
        root = world_group.Translate_ranks([0], cart_group)[0]
        world_group.Free()
        cart_group.Free()
        coordinate = cart.Get_coords(cart.rank)[0]
        counts, offsets = partition(n - 1, comm.size)
        count, first = int(counts[coordinate]), int(offsets[coordinate])
        current, following = np.empty(count + 2), np.empty(count + 2)
        x = np.linspace(0, 1, n + 1) if comm.rank == 0 else None
        whole = initial(x) if comm.rank == 0 else None
        if comm.rank == 0:
            whole[0], whole[-1] = -1, 1
        cart.Scatterv(
            [whole[1:-1], counts, offsets, MPI.DOUBLE] if comm.rank == 0 else None,
            current[1:-1],
            root=root,
        )
        left, right = cart.Shift(0, 1)
        checkpoints = sorted(set([0, steps // 4, steps // 2, 3 * steps // 4, steps]))
        snapshots = [whole.copy()] if comm.rank == 0 else None
        for step in range(1, steps + 1):
            # Обмениваем старый слой до вычисления нового. Передаются срезы-буферы.
            cart.Sendrecv(
                current[-2:-1],
                dest=right,
                sendtag=10,
                recvbuf=current[:1],
                source=left,
                recvtag=10,
            )
            cart.Sendrecv(
                current[1:2],
                dest=left,
                sendtag=11,
                recvbuf=current[-1:],
                source=right,
                recvtag=11,
            )
            if coordinate == 0:
                current[0] = -1
            if coordinate == comm.size - 1:
                current[-1] = 1
            advance(current, following[1:-1], diffusion, dt / (2 * h), dt)
            current, following = following, current
            if step % 1000 == 0 or step == steps:
                finite = cart.allreduce(
                    bool(np.isfinite(current[1:-1]).all()), op=MPI.LAND
                )
                if not finite:
                    raise ValueError(f"Неконечное решение на шаге {step}")
            if step in checkpoints[1:]:
                cart.Gatherv(
                    current[1:-1],
                    (
                        [whole[1:-1], counts, offsets, MPI.DOUBLE]
                        if comm.rank == 0
                        else None
                    ),
                    root=root,
                )
                if comm.rank == 0:
                    snapshots.append(whole.copy())
        if comm.rank == 0:
            return x, np.array(checkpoints) * dt, np.array(snapshots)
        return None
    finally:
        cart.Free()
