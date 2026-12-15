"""Chapter 8: the Rabi chevron, and a level decaying into a quasi-continuum."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(1, 2, figsize=(bs.FULL, 2.5), gridspec_kw=dict(wspace=0.32))

# (a) P_e(Delta, t) = Omega^2/Omega_R^2 sin^2(Omega_R t/2)
Om = 1.0
D = np.linspace(-5, 5, 500)
t = np.linspace(0, 6 * np.pi, 600)
OR = np.sqrt(Om**2 + D[None, :] ** 2)
P = Om**2 / OR**2 * np.sin(OR * t[:, None] / 2) ** 2
a = axes[0]
a.imshow(P, origin="lower", aspect="auto", extent=(D[0], D[-1], 0, t[-1] / np.pi), cmap="magma", rasterized=True)
a.set_xlabel(r"detuning $\Delta/\Omega$")
a.set_ylabel(r"$\Omega t/\pi$")
a.set_title("Rabi chevron")
bs.label(a, "a", x=-0.22, y=1.1)

# (b) one level coupled to an evenly spaced band: populations P(E, t) narrow
# from a sinc^2 to a Lorentzian of width Gamma = 2 pi v^2 / delta
n, delta, v = 801, 0.01, 0.02
E = (np.arange(n) - n // 2) * delta
H = np.zeros((n + 1, n + 1))
H[1:, 1:] = np.diag(E)
H[0, 1:] = H[1:, 0] = v
w, U = np.linalg.eigh(H)
c0 = U[0, :]
tt = np.linspace(0, 24, 400)
amp = (U[1:, :] * c0[None, :]) @ np.exp(-1j * np.outer(w, tt))  # <k|e^{-iHt}|0>
Pk = np.abs(amp.T) ** 2 / delta
Gam = 2 * np.pi * v**2 / delta
b = axes[1]
b.imshow(
    Pk,
    origin="lower",
    aspect="auto",
    extent=(E[0] / Gam, E[-1] / Gam, 0, tt[-1] * Gam),
    cmap="magma",
    vmax=np.percentile(Pk, 99.7),
    rasterized=True,
)
b.set_xlim(-6, 6)
b.set_xlabel(r"energy $E/\Gamma$")
b.set_ylabel(r"$\Gamma t$")
b.set_title("decay into a continuum")
surv = np.abs(c0**2 @ np.exp(-1j * np.outer(w, tt))) ** 2
ins = b.inset_axes([0.62, 0.62, 0.34, 0.33])
ins.semilogy(tt * Gam, surv, color="w", lw=0.8)
ins.semilogy(tt * Gam, np.exp(-Gam * tt), "--", color=bs.YELLOW, lw=0.7)
ins.set_ylim(1e-3, 1.2)
ins.tick_params(colors="w", labelsize=5)
ins.patch.set_alpha(0)
for s in ins.spines.values():
    s.set_color("w")
bs.label(b, "b", x=-0.22, y=1.1)
bs.save(fig, "ch08_chevron")
