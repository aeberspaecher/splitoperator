"""Chapter 7: branched flow and Anderson localization."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

import so_schroedinger as so

# (a) branched flow, as in notebook 04
size = ((0.0, 128.0), (-40.0, 40.0))
N = (512, 320)
x = np.linspace(*size[0], N[0], endpoint=False)
y = np.linspace(*size[1], N[1], endpoint=False)
E = 8.0
k = np.sqrt(2 * E)
ell = 2.0
dV = 0.05 * E
pot = so.RandomPotential2d(lambda dx, dy: np.exp(-(dx**2 + dy**2) / (2 * ell**2)), x, y, dV, rng=7)
absorber = so.BoundaryAbsorber2d(size, width=6.0, strength=3.0)
psi0 = so.Gaussian2d(x0=10.0, y0=0.0, sigma_x=2.0, sigma_y=1.0, px=k)
grid = so.Grid2d(size, N, pot, psi0, absorber=absorber)
acc = so.analyzers.IntegratedDensity()
acc(grid)
so.SplitOperator().propagate(grid, 0.02, int(30.0 / 0.02), callback=acc)
rho2 = acc.density

# (b) Anderson localization in white noise: eigenstates near E = k0^2/2

L, n = 2000.0, 16384
xs = np.linspace(-L / 2, L / 2, n, endpoint=False)
dx = xs[1] - xs[0]
k0 = 1.0
xi = 30.0
s = np.sqrt(2 * k0**2 / (xi * dx))  # 1/xi = C(2k)/(2k^2) with C = s^2 dx
rng = np.random.default_rng(3)
V = rng.normal(0.0, s, n)
H = sp.diags([np.full(n - 1, -0.5 / dx**2), 1 / dx**2 + V, np.full(n - 1, -0.5 / dx**2)], [-1, 0, 1], format="csc")
vals, vecs = sla.eigsh(H, k=60, sigma=k0**2 / 2)
half = 1300
shifted = []
for j in range(vecs.shape[1]):
    phi = vecs[:, j]
    i0 = np.argmax(abs(phi))
    if half < i0 < n - half - 1:
        seg = abs(phi[i0 - half : i0 + half + 1]) ** 2
        shifted.append(np.log(seg / seg.max()))
logrho = np.mean(shifted, axis=0)
xs = (np.arange(-half, half + 1)) * dx
fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.2), gridspec_kw=dict(wspace=0.3, width_ratios=[1.35, 1]))
a.imshow(
    np.sqrt(rho2).T,
    origin="lower",
    aspect="auto",
    extent=(*size[0], *size[1]),
    cmap="inferno",
    vmax=np.percentile(np.sqrt(rho2), 99.7),
    rasterized=True,
)
Lb = ell * (E / dV) ** (2 / 3)
a.axvline(10 + Lb, color="w", ls="--", lw=0.6)
a.set_xlim(0, 122)
a.set_ylim(-34, 34)
a.set_xlabel("$x$")
a.set_ylabel("$y$")
bs.label(a, "a", x=-0.15)

b.plot(xs, logrho / np.log(10), color=bs.BLUE, lw=0.6)
xr = np.linspace(0, xs[-1], 10)
b.plot(xr, -2 * xr / xi / np.log(10), "--", color=bs.ORANGE)
b.plot(-xr, -2 * xr / xi / np.log(10), "--", color=bs.ORANGE)
b.set_xlim(xs[0], xs[-1])
b.set_ylim(-8, 0.3)
b.set_xlabel("$x - x_\\mathrm{max}$")
b.set_ylabel(r"$\langle\log_{10}|\phi|^2\rangle$")
bs.label(b, "b", x=-0.22)
bs.save(fig, "ch07_disorder")
