"""Chapter 4: quantum reflection from a cliff, resonant tunneling, and a 2D
packet scattered by a disc."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

X = 60.0
fig, axes = plt.subplots(1, 2, figsize=(bs.FULL, 2.5), gridspec_kw=dict(wspace=0.3))
absorber = so.ManolopoulosAbsorber1d(0.3, -X, X, delta=0.2)
# (a) a downward step (a cliff) still reflects slow particles
cliff = so.FunctionPotential(lambda x: -2.0 * 0.5 * (1 + np.tanh(x / 0.2)))
grid = so.Grid1d((-X, X), 2048, cliff, so.Gaussian1d(-15.0, 3.0, 0.6), absorber=absorber)
psi, t = bs.evolve(grid, 0.05, 6, 300, field="psi")
a = axes[0]
a.imshow(bs.phase_rgb(psi, gamma=0.45), origin="lower", aspect="auto", extent=(-X, X, 0, t[-1]), rasterized=True)
a.axvline(0, color="w", lw=0.4, ls=":")
a.set_xlim(-35, 35)
a.set_xlabel("$x$")
a.set_ylabel("$t$")
a.set_title("reflection from a cliff")
bs.label(a, "a", x=-0.2, y=1.1)


# (b) resonant tunneling: a packet tuned to the quasi-bound level leaks out slowly
def double_barrier(x):
    return 1.0 * (np.exp(-(((x + 2.5) / 0.35) ** 2)) + np.exp(-(((x - 2.5) / 0.35) ** 2)))


# the quasi-bound level: lowest state between the barriers in a closed box
inner = so.Grid1d((-2.5, 2.5), 128, so.ConstantPotential(0.0), so.Gaussian1d(0.0, 1.0, 0.0))
K_RES = 0.0
ks = np.linspace(0.3, 1.2, 400)
xs = np.linspace(-6, 6, 4000)
dxs = xs[1] - xs[0]
Vs = double_barrier(xs)


def trans(k):
    # transfer through the double barrier by integrating psi'' = 2(V - E) psi from the right
    E = k**2 / 2
    psi, dpsi = np.exp(1j * k * xs[-1]), 1j * k * np.exp(1j * k * xs[-1])
    for i in range(len(xs) - 1, 0, -1):
        dpsi -= 2 * (Vs[i] - E) * psi * dxs
        psi -= dpsi * dxs
    a = 0.5 * (psi + dpsi / (1j * k)) * np.exp(-1j * k * xs[0])
    return 1 / abs(a) ** 2


K_RES = ks[np.argmax([trans(k) for k in ks])]
print("resonant k", K_RES)
grid = so.Grid1d(
    (-X, X), 4096, so.FunctionPotential(double_barrier), so.Gaussian1d(-40.0, 8.0, K_RES), absorber=absorber
)
states = None
rho, t = bs.evolve(grid, 0.05, 12, 320)
b = axes[1]
bs.carpet(b, rho, (-X, X, 0, t[-1]), log=1e-5)
b.axvline(-2.5, color="w", lw=0.4, ls=":")
b.axvline(2.5, color="w", lw=0.4, ls=":")
b.set_xlim(-50, 50)
b.set_title("double barrier")
bs.label(b, "b", x=-0.2, y=1.1)
bs.save(fig, "ch04_surprises")

# 2D: a packet on a hard disc -- reflection, shadow and diffraction
size = ((-30.0, 30.0), (-30.0, 30.0))
disc = so.FunctionPotential(lambda r: 20.0 * (r[0] ** 2 + r[1] ** 2 < 3.0**2))
grid = so.Grid2d(
    size, 512, disc, so.Gaussian2d(-14.0, 0.0, 4.0, 4.0, 2.5, 0.0), absorber=so.BoundaryAbsorber2d(size, 4.0, 0.5)
)
prop = so.SplitOperator()
fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 2.0), gridspec_kw=dict(wspace=0.06))
shots = [0.0, 4.5, 8.0]
dt = 0.01
for ax, ts in zip(axes, shots, strict=True):
    prop.propagate(grid, dt, int(round((ts - grid.t) / dt)))
    ax.imshow(bs.phase_rgb(np.array(grid.psi).T, gamma=0.7), origin="lower", extent=(-30, 30, -30, 30), rasterized=True)
    th = np.linspace(0, 2 * np.pi, 100)
    ax.plot(3 * np.cos(th), 3 * np.sin(th), color="w", lw=0.5)
    ax.set_xlim(-25, 25)
    ax.set_ylim(-18, 18)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.03, 0.95, f"$t = {ts:g}$", color="w", transform=ax.transAxes, va="top")
bs.save(fig, "ch04_disc")
