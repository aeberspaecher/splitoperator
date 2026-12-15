"""Chapter 9: Landau-Zener transitions."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

Delta = 1.0


def H(t, alpha):
    return np.array([[alpha * t / 2, Delta / 2], [Delta / 2, -alpha * t / 2]])


def sweep(alpha, T, t_eval=None):
    def rhs(t, y):
        c = y[:2] + 1j * y[2:]
        d = -1j * H(t, alpha) @ c
        return np.concatenate([d.real, d.imag])

    # start in the lower adiabatic state at t = -T
    w, v = np.linalg.eigh(H(-T, alpha))
    c0 = v[:, 0]
    sol = solve_ivp(rhs, (-T, T), np.concatenate([c0.real, c0.imag]), t_eval=t_eval, rtol=1e-9, atol=1e-11)
    c = sol.y[:2] + 1j * sol.y[2:]
    up = []
    for k, t in enumerate(sol.t):
        w, v = np.linalg.eigh(H(t, alpha))
        up.append(abs(np.vdot(v[:, 1], c[:, k])) ** 2)
    return sol.t, np.array(up)


fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.1), gridspec_kw=dict(wspace=0.3))
for i, alpha in enumerate([0.5, 1.0, 3.0]):
    t, up = sweep(alpha, 40.0, np.linspace(-40, 40, 3000))
    a.plot(t * alpha / Delta, up, color=bs.CYCLE[i], label=rf"$\alpha = {alpha}$")
    a.axhline(np.exp(-np.pi * Delta**2 / (2 * alpha)), color=bs.CYCLE[i], ls=":", lw=0.7)
a.set_xlim(-10, 10)
a.set_xlabel(r"$\alpha t/\Delta$")
a.set_ylabel("upper adiabatic state")
a.legend(loc="upper left")
bs.label(a, "a", x=-0.2)

alphas = np.logspace(-1, 1.3, 14)
P = [sweep(al, 80.0 / al, np.array([-80.0 / al, 80.0 / al]))[1][-1] for al in alphas]
al = np.logspace(-1, 1.3, 200)
b.semilogx(al, np.exp(-np.pi * Delta**2 / (2 * al)), color=bs.BLUE)
b.semilogx(alphas, P, "o", ms=3, color=bs.ORANGE)
b.set_xlabel(r"sweep rate $\alpha/\Delta^2$")
b.set_ylabel(r"$P_\mathrm{LZ}$")
bs.label(b, "b", x=-0.2)
bs.save(fig, "ch09_landau_zener")
