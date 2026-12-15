"""Chapter 3: autocorrelation and spectrum of a Morse wavepacket."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so
from so_schroedinger.analyzers import AutoCorrelation

D, a = 30.0, 0.15
omega = a * np.sqrt(2 * D)
T_rev = 8 * np.pi * D / omega**2
morse = so.FunctionPotential(lambda x: D * (1 - np.exp(-a * x)) ** 2)
psi0 = so.Gaussian1d(-1.5, 1 / np.sqrt(omega), 0.0)
grid = so.Grid1d((-6.0, 58.0), 1024, morse, psi0)
dt = 0.05
n_steps = int(1.1 * T_rev / dt)
ac = AutoCorrelation()
so.SplitOperator().propagate(grid, dt, n_steps, callback=ac, every=1)
t, C = ac.t, ac.C

fig, (a1, a2) = plt.subplots(1, 2, figsize=(bs.FULL, 2.1), gridspec_kw=dict(wspace=0.3, width_ratios=[1.6, 1]))
a1.plot(t / T_rev, abs(C), color=bs.BLUE, lw=0.5)
a1.set_xlabel(r"$t/T_\mathrm{rev}$")
a1.set_ylabel(r"$|C(t)|$")
a1.set_xlim(0, 1.1)
a1.set_ylim(0, 1.02)
bs.label(a1, "a", x=-0.12)

E, amp = ac.spectrum()
n = np.arange(0, int(2 * D / omega))
En = omega * (n + 0.5) - omega**2 / (4 * D) * (n + 0.5) ** 2
a2.plot(E, amp / amp.max(), color=bs.BLUE, lw=0.8)
# exact weights for comparison would need eigenstates; mark the level positions
En = En[En < 9]
a2.plot(En, np.full_like(En, 1.06), "|", ms=4, color=bs.ORANGE, clip_on=False)
a2.set_xlim(0, 9)
a2.set_ylim(0, 1.1)
a2.set_xlabel("$E$")
a2.set_ylabel("spectrum")
bs.label(a2, "b", x=-0.25)
bs.save(fig, "ch03_morse")
