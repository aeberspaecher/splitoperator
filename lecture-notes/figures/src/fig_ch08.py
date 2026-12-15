"""Chapter 8: first-order line shape and Rabi oscillations."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.1), gridspec_kw=dict(wspace=0.3))
D = np.linspace(-3, 3, 2001)
for i, t in enumerate([5, 10, 20]):
    y = np.sinc(D * t / (2 * np.pi)) ** 2
    a.plot(D, y, color=bs.CYCLE[i], label=f"$t = {t}$")
a.set_xlabel(r"detuning $\Delta$")
a.set_ylabel(r"$P/(|F_{fi}|^2t^2)$")
a.legend(loc="upper right")
bs.label(a, "a", x=-0.2)

w0, Om = 1.0, 0.1


def rhs(t, c, w):
    g, e = c[0] + 1j * c[1], c[2] + 1j * c[3]
    # H = w0/2 sz + Om cos(w t) sx (Schroedinger picture)
    dg = -1j * (-w0 / 2 * g + Om * np.cos(w * t) * e)
    de = -1j * (w0 / 2 * e + Om * np.cos(w * t) * g)
    return [dg.real, dg.imag, de.real, de.imag]


tt = np.linspace(0, 2.2 * 2 * np.pi / Om, 2000)
for i, det in enumerate([0.0, Om, 2 * Om]):
    w = w0 + det
    sol = solve_ivp(rhs, (0, tt[-1]), [1, 0, 0, 0], t_eval=tt, args=(w,), rtol=1e-9, atol=1e-11)
    Pe = sol.y[2] ** 2 + sol.y[3] ** 2
    R = np.sqrt(Om**2 + det**2)
    b.plot(
        Om * tt / (2 * np.pi),
        Om**2 / R**2 * np.sin(R * tt / 2) ** 2,
        color=bs.CYCLE[i],
        label=[r"$\Delta = 0$", r"$\Delta = \Omega$", r"$\Delta = 2\Omega$"][i],
    )
    b.plot(Om * tt[::40] / (2 * np.pi), Pe[::40], "o", ms=2, color=bs.CYCLE[i])
b.set_xlabel(r"$\Omega t/2\pi$")
b.set_ylabel("$P_e$")
b.set_ylim(0, 1.05)
b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7)
bs.label(b, "b", x=-0.2)
bs.save(fig, "ch08_rabi")
