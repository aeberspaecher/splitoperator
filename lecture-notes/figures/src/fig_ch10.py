"""Chapter 10: dynamical localization in the kicked rotor."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

K, hbar = 5.0, 1.0
n_kicks = 1000
# quantum: wavefunction on the circle, momenta p = hbar m
N = 4096
theta = 2 * np.pi * np.arange(N) / N
m = np.fft.fftfreq(N, 1.0 / N)
kick = np.exp(-1j * K / hbar * np.cos(theta))
free = np.exp(-1j * hbar * m**2 / 2)
psi = np.ones(N, complex) / np.sqrt(N)  # p = 0
E_q = []
for _ in range(n_kicks):
    psi = np.fft.ifft(free * np.fft.fft(kick * psi))
    phi = np.fft.fft(psi) / np.sqrt(N)
    E_q.append(np.sum(abs(phi) ** 2 * (hbar * m) ** 2) / 2)
P = abs(np.fft.fft(psi) / np.sqrt(N)) ** 2

# classical: standard map, ensemble at p = 0
rng = np.random.default_rng(0)
th = rng.uniform(0, 2 * np.pi, 10000)
p = np.zeros_like(th)
E_c = []
for _ in range(n_kicks):
    p = p + K * np.sin(th)
    th = (th + p) % (2 * np.pi)
    E_c.append(np.mean(p**2) / 2)

fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.1), gridspec_kw=dict(wspace=0.32))
n = np.arange(1, n_kicks + 1)
a.plot(n, E_c, color=bs.GREY, label="classical")
a.plot(n, E_q, color=bs.BLUE, label="quantum")
a.set_xlabel("kicks $n$")
a.set_ylabel(r"$\langle p^2\rangle/2$")
a.legend(loc="upper left")
bs.label(a, "a", x=-0.22)
order = np.argsort(m)
b.semilogy(hbar * m[order], P[order], color=bs.BLUE, lw=0.6)
b.set_xlim(-250, 250)
b.set_ylim(1e-14, 1)
b.set_xlabel("$p$")
b.set_ylabel(r"$|\tilde\psi(p)|^2$")
bs.label(b, "b", x=-0.22)
bs.save(fig, "ch10_kicked_rotor")
