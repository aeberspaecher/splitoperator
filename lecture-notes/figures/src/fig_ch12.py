"""Chapter 12: quantum jumps and the Zeno effect."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

Om, Gam = 1.0, 0.2
H = 0.5 * Om * np.array([[0, 1], [1, 0]], complex)  # basis (g, e)
L = np.sqrt(Gam) * np.array([[0, 1], [0, 0]], complex)  # |g><e|
Heff = H - 0.5j * L.conj().T @ L
dt, T = 0.01, 30.0
n = int(T / dt)
U = expm(-1j * Heff * dt)
rng = np.random.default_rng(2)
t = np.arange(n + 1) * dt


def trajectory():
    psi = np.array([1, 0], complex)
    pe = [0.0]
    for _ in range(n):
        phi = U @ psi
        dp = 1 - np.vdot(phi, phi).real
        if rng.random() < dp:
            psi = np.array([1, 0], complex)
        else:
            psi = phi / np.linalg.norm(phi)
        pe.append(abs(psi[1]) ** 2)
    return np.array(pe)


trajs = np.array([trajectory() for _ in range(500)])

# Lindblad: vectorized density matrix
I2 = np.eye(2)
Lsup = (
    -1j * (np.kron(H, I2) - np.kron(I2, H.T))
    + np.kron(L, L.conj())
    - 0.5 * np.kron(L.conj().T @ L, I2)
    - 0.5 * np.kron(I2, (L.conj().T @ L).T)
)
S = expm(Lsup * dt)
rho = np.array([1, 0, 0, 0], complex)
pl = [0.0]
for _ in range(n):
    rho = S @ rho
    pl.append(rho[3].real)

fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.1), gridspec_kw=dict(wspace=0.3, width_ratios=[1.5, 1]))
for k, c in zip((0, 1), (bs.SKY, bs.GREEN), strict=True):
    a.plot(t, trajs[k], color=c, lw=0.6)
a.plot(t, pl, color=bs.BLUE, lw=1.4, label="Lindblad")
a.plot(t[::60], trajs.mean(axis=0)[::60], "o", ms=2.5, color=bs.ORANGE, label="500 trajectories")
a.set_xlabel(r"$\Omega t$")
a.set_ylabel("$P_e$")
a.set_ylim(0, 1.05)
a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
bs.label(a, "a", x=-0.14)

ns = np.arange(1, 33)
tau = np.pi / ns  # pi pulse split into n intervals
P = np.cos(tau / 2) ** (2 * ns)
b.plot(ns, P, "o", ms=3, color=bs.BLUE)
nn = np.linspace(1, 32, 200)
b.plot(nn, np.exp(-(np.pi**2) / (4 * nn)), color=bs.GREY, lw=0.8)
b.set_xlabel("measurements $n$")
b.set_ylabel("ground state survives")
b.set_ylim(0, 1.02)
bs.label(b, "b", x=-0.25)
bs.save(fig, "ch12_jumps")
