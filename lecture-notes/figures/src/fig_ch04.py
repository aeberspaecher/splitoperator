"""Chapter 4: a packet on a barrier, and transmission of barriers."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import so_schroedinger as so

# (a) x-t plot
barrier = so.GaussBarrier1d(x0=0.0, V0=2.0, sigma=0.5)
grid = so.Grid1d((-60.0, 60.0), 2048, barrier, so.Gaussian1d(-15.0, 3.0, 2.0))
prop = so.SplitOperator()
dt, every, n_frames = 0.02, 5, 360
rho = []
for _ in range(n_frames):
    rho.append(abs(grid.psi) ** 2)
    prop.propagate(grid, dt, every)
rho = np.array(rho)
t = np.arange(n_frames) * dt * every

fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.3), gridspec_kw=dict(wspace=0.3))
a.imshow(
    rho,
    origin="lower",
    aspect="auto",
    extent=(grid.x_vals[0], grid.x_vals[-1], 0, t[-1]),
    norm=LogNorm(vmin=1e-4, vmax=rho.max()),
    cmap="magma",
    rasterized=True,
)
a.axvline(0, color="w", lw=0.5, ls=":")
a.set_xlim(-40, 40)
a.set_xlabel("$x$")
a.set_ylabel("$t$")
bs.label(a, "a", x=-0.22)


# (b) transfer matrices for piecewise constant potentials
def transmission(E, edges, heights):
    """T(E) for V = heights[i] on (edges[i], edges[i+1]), zero outside."""
    out = []
    for e in E:
        k0 = np.sqrt(2 * e + 0j)
        ks = [k0] + [np.sqrt(2 * (e - v) + 0j) for v in heights] + [k0]
        xs = list(edges)
        tm = np.eye(2, dtype=complex)
        for i, x in enumerate(xs):
            k1, k2 = ks[i], ks[i + 1]
            # match A e^{ikx} + B e^{-ikx} at x
            m1 = np.array(
                [
                    [np.exp(1j * k1 * x), np.exp(-1j * k1 * x)],
                    [1j * k1 * np.exp(1j * k1 * x), -1j * k1 * np.exp(-1j * k1 * x)],
                ]
            )
            m2 = np.array(
                [
                    [np.exp(1j * k2 * x), np.exp(-1j * k2 * x)],
                    [1j * k2 * np.exp(1j * k2 * x), -1j * k2 * np.exp(-1j * k2 * x)],
                ]
            )
            tm = np.linalg.solve(m2, m1) @ tm
        # (A_out, B_out) = tm (1, r); B_out = 0
        r = -tm[1, 0] / tm[1, 1]
        tt = tm[0, 0] + tm[0, 1] * r
        out.append(abs(tt) ** 2)
    return np.array(out)


E = np.linspace(0.005, 3.0, 1500)
V0, w = 1.0, 1.5
T1 = transmission(E, [0, w], [V0])
T2 = transmission(E, [0, w, w + 4, 2 * w + 4], [V0, 0.0, V0])
b.plot(E / V0, T1, color=bs.BLUE, label="one barrier")
b.plot(E / V0, T2, color=bs.ORANGE, lw=0.9, label="two barriers")
b.set_xlabel("$E/V_0$")
b.set_ylabel("$T(E)$")
b.set_ylim(0, 1.05)
b.legend(loc="lower right")
bs.label(b, "b", x=-0.2)
bs.save(fig, "ch04_barrier")
