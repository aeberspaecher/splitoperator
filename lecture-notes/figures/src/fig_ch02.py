"""Chapter 2: orders of the split-operator method."""
import numpy as np
import matplotlib.pyplot as plt

import bookstyle as bs
import so_schroedinger as so

T = 2 * np.pi
x0 = 2.0


def run(order, n_steps):
    grid = so.Grid1d((-12.0, 12.0), 256, so.HarmOscPot(1.0), so.Gaussian1d(x0, 1.0, 0.0))
    so.SplitOperator(order=order).propagate(grid, T / n_steps, n_steps)
    exact = so.Gaussian1d(x0, 1.0, 0.0).psi(grid.x_vals)
    exact = exact / np.sqrt(np.sum(abs(exact) ** 2) * grid.dx)
    # after one period the state is -psi(0) (phase exp(-i omega T/2))
    return np.sqrt(np.sum(abs(grid.psi + exact) ** 2) * grid.dx)


cost = {2: 1, 4: 3, 6: 9}
steps = {2: [8, 16, 32, 64, 128, 256, 512, 1024, 2048],
         4: [8, 16, 32, 64, 128, 256, 512],
         6: [8, 12, 16, 24, 32, 48, 64, 96]}
fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.2), gridspec_kw=dict(wspace=0.32))
for i, order in enumerate([2, 4, 6]):
    n = np.array(steps[order])
    err = np.array([run(order, k) for k in n])
    dt = T / n
    a.loglog(dt, err, "o-", ms=3, color=bs.CYCLE[i], label=f"order {order}")
    b.loglog(n * cost[order], err, "o-", ms=3, color=bs.CYCLE[i], label=f"order {order}")
for ax in (a, b):
    ax.set_ylim(1e-13, 3)
    ax.set_ylabel("error")
a.set_xlabel(r"time step $\Delta t$")
b.set_xlabel("FFT pairs per period")
a.legend(loc="lower right")
bs.label(a, "a", x=-0.22)
bs.label(b, "b", x=-0.22)
bs.save(fig, "ch02_orders")
