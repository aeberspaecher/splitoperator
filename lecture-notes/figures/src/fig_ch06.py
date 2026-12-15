"""Chapter 6: Wigner and Husimi functions."""

import bookstyle as bs
import matplotlib.pyplot as plt

import so_schroedinger as so
from so_schroedinger.phasespace import husimi, wigner

cat = so.Gaussian1d(-4.0, 1.0, 0.0) + so.Gaussian1d(4.0, 1.0, 0.0)
g = so.Grid1d((-16.0, 16.0), 512, so.ConstantPotential(0.0), cat)
x, p, W = wigner(g, x_lim=(-7, 7), p_lim=(-3, 3))
xh, ph, Q = husimi(g, sigma=1.0, x_lim=(-7, 7), p_lim=(-3, 3))

quartic = so.FunctionPotential(lambda x: x**4 / 4)
gq = so.Grid1d((-10.0, 10.0), 512, quartic, so.Gaussian1d(3.0, 0.5, 0.0))
so.SplitOperator().propagate(gq, 0.002, 1500)
xq, pq, Wq = wigner(gq, x_lim=(-3.6, 3.6), p_lim=(-7.5, 7.5))

fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 1.95), gridspec_kw=dict(wspace=0.38))
for ax, (xx, pp, F), lab in zip(axes, [(x, p, W), (xh, ph, Q), (xq, pq, Wq)], "abc", strict=True):
    m = abs(F).max()
    ax.imshow(
        F.T,
        origin="lower",
        aspect="auto",
        extent=(xx[0], xx[-1], pp[0], pp[-1]),
        cmap="RdBu_r",
        vmin=-m,
        vmax=m,
        rasterized=True,
    )
    ax.set_xlabel("$x$")
    ax.set_ylabel("$p$", labelpad=1)
    bs.label(ax, lab, x=-0.3)
bs.save(fig, "ch06_wigner")
