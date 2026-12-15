"""Chapter 3: the quantum carpet of a particle in a box, tunneling in a double well,
and imaginary-time relaxation."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

# (a) quantum carpet: exact eigenmode sum in a box of length 1 (hbar = m = 1)
L = 1.0
x = np.linspace(0, L, 900)
n = np.arange(1, 500)
E = (n * np.pi / L) ** 2 / 2
T_rev = 4 * L**2 / np.pi
x0, s, p0 = 0.5, 0.025, 0.0
phi = np.sqrt(2 / L) * np.sin(np.outer(n, x) * np.pi / L)
psi0 = np.exp(-((x - x0) ** 2) / (2 * s**2) + 1j * p0 * x)
c = phi @ psi0 * (x[1] - x[0])
t = np.linspace(0, T_rev, 1800)
rho = np.abs((c[None, :] * np.exp(-1j * np.outer(t, E))) @ phi) ** 2

fig, a = plt.subplots(figsize=(bs.FULL, 2.4))
a.imshow(
    rho.T**0.7,
    origin="lower",
    aspect="auto",
    extent=(0, 1, 0, 1),
    cmap="magma",
    vmax=np.percentile(rho, 99.7) ** 0.7,
    rasterized=True,
)
a.set_xlabel(r"$t/T_\mathrm{rev}$")
a.set_ylabel("$x/L$")
for f in [0.25, 0.5, 0.75]:
    a.axvline(f, color="w", lw=0.4, ls=":")
for f, s_ in [(0.25, r"$\frac14$"), (0.5, r"$\frac12$"), (0.75, r"$\frac34$")]:
    a.text(f, 1.02, s_, ha="center", va="bottom", transform=a.get_xaxis_transform())
bs.save(fig, "ch03_quantum_carpet")

fig = plt.figure(figsize=(bs.FULL, 2.5))
gs = fig.add_gridspec(1, 2, wspace=0.32)

# (b) tunneling in a symmetric double well
V = so.FunctionPotential(lambda x: 0.02 * (x**2 - 9.0) ** 2)
grid = so.Grid1d((-10.0, 10.0), 512, V, so.Gaussian1d(-3.0, 0.65, 0.0))
(E0, E1), states = so.diagonalize(grid, 2)
left = (states[0] + states[1]) / np.sqrt(2)
if np.sum(abs(left[grid.x_vals < 0]) ** 2) < 0.5:
    left = (states[0] - states[1]) / np.sqrt(2)
grid.psi = left
T_tun = np.pi / (E1 - E0)
nframes = 300
every = int(np.ceil(2 * T_tun / nframes / 0.02))
dt = 2 * T_tun / nframes / every
rho, tt = bs.evolve(grid, dt, every, nframes)
b = fig.add_subplot(gs[0])
bs.carpet(b, rho, (-10, 10, 0, tt[-1] / T_tun), ylabel=r"$t/T$")
b.set_xlim(-6, 6)
b.set_title("tunneling")
bs.label(b, "a", x=-0.2, y=1.1)

# (c) imaginary time: a random start relaxes to the ground state
rng = np.random.default_rng(3)
V2 = so.FunctionPotential(lambda x: 0.5 * x**2 + 0.3 * np.sin(2 * x) + 0.02 * x**4)
grid = so.Grid1d((-10.0, 10.0), 512, V2, so.Gaussian1d(0.0, 1.0, 0.0))
xg = grid.x_vals
k2 = grid.k_squared
Vx = np.real(grid.V)
noise = rng.normal(size=xg.size)
kern = np.exp(-((np.fft.fftfreq(xg.size, grid.dx) * 2 * np.pi) ** 2) / (2 * 1.5**2))
psi = np.real(np.fft.ifft(kern * np.fft.fft(noise))) * np.exp(-(xg**2) / 8)
dtau = 0.01
cc = fig.add_subplot(gs[1])
cmap = plt.get_cmap("viridis")
shots = [0, 20, 60, 150, 400]
step = 0
for i, m in enumerate(shots):
    while step < m:
        psi = np.exp(-Vx * dtau / 2) * psi
        psi = np.fft.ifft(np.exp(-k2 * dtau / 2) * np.fft.fft(psi))
        psi = np.exp(-Vx * dtau / 2) * psi
        psi /= np.sqrt(np.sum(abs(psi) ** 2) * grid.dx)
        step += 1
    p = psi / np.sqrt(np.sum(abs(psi) ** 2) * grid.dx)
    cc.plot(
        xg,
        np.real(p),
        color=cmap(i / (len(shots) - 1)),
        lw=0.6 + 0.5 * (m == shots[-1]),
        label=rf"$\tau = {m * dtau:g}$",
    )
cc.legend(loc="upper left", fontsize=6, handlelength=1)
cc.set_xlim(-4, 4)
cc.set_ylim(-0.8, 1.3)
cc.set_xlabel("$x$")
cc.set_ylabel(r"$\psi$")
cc.set_title("imaginary time")
bs.label(cc, "b", x=-0.2, y=1.1)
bs.save(fig, "ch03_carpets")
