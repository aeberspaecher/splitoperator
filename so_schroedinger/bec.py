r"""Bose-Einstein condensates: helpers for the Gross-Pitaevskii equation.

A grid created with a nonlinearity ``g`` propagates the Gross-Pitaevskii
equation

$$i\partial_t\psi = \Big(-\tfrac12\nabla^2 + V + g|\psi|^2\Big)\psi,$$

with $\psi$ normalized to 1, so that $g$ includes the number of atoms
($g = N g_\mathrm{1d}$ in 1d). $g > 0$ is a repulsive, $g < 0$ an
attractive condensate. ``so.ground_state`` then finds the condensate ground
state, and the functions here give the Thomas-Fermi approximation, dark
solitons and bright solitons:

>>> grid = so.Grid1d((-20, 20), 1024, so.HarmOscPot(1.0), psi0, g=500.0)
>>> mu, psi_tf = thomas_fermi(grid)
>>> so.ground_state(grid)
>>> imprint_dark_soliton(grid, x0=1.0)
"""

import numpy as np

from .wavepackets import WavePacket

__all__ = ["thomas_fermi", "healing_length", "imprint_dark_soliton", "BrightSoliton1d"]


def thomas_fermi(grid, g=None):
    r"""Thomas-Fermi approximation of the ground state, which neglects the
    kinetic energy: $|\psi|^2 = \max(\mu - V, 0)/g$, with the chemical
    potential $\mu$ fixed by the normalization.

    Good for strong repulsion, where the condensate is much wider than the
    healing length; it misses the smooth edge of width
    $\sim(2\,|V'|)^{-1/3}$ where the density goes to zero.

    Parameters
    ----------
    grid : Grid1d or Grid2d
        Grid with the trap potential (time-independent part at ``grid.t``).
    g : float, optional
        Nonlinearity, ``grid.g`` by default; must be positive.

    Returns
    -------
    mu : float
        Chemical potential.
    psi : array
        Normalized Thomas-Fermi wavefunction on the grid.
    """

    g = grid.g if g is None else float(g)
    if g <= 0:
        raise ValueError("the Thomas-Fermi approximation needs g > 0")
    V = np.real(np.asarray(grid.V) - grid._absorber0)

    def norm(mu):
        return np.sum(np.maximum(mu - V, 0.0)) * grid.dV / g

    lo, hi = V.min(), V.min() + 1.0
    while norm(hi) < 1:
        hi = V.min() + 2 * (hi - V.min())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if norm(mid) < 1 else (lo, mid)
    mu = 0.5 * (lo + hi)
    psi = np.sqrt(np.maximum(mu - V, 0.0) / g)
    return mu, psi / np.sqrt(np.sum(psi**2) * grid.dV)


def healing_length(g, n):
    r"""Healing length $\xi = 1/\sqrt{g n}$ at density $n$: the width of a
    dark soliton, $\psi \propto \tanh(x/\xi)$, and the length over which the
    density recovers next to a wall. The speed of sound is $c = \sqrt{g n} = 1/\xi$."""
    return 1.0 / np.sqrt(g * n)


def imprint_dark_soliton(grid, x0, v=0.0):
    r"""Multiply ``grid.psi`` (1d) by a dark (or gray) soliton at ``x0``,

    $$\psi \to \psi\,\Big[i\frac{v}{c} + \sqrt{1 - v^2/c^2}\,
    \tanh\Big(\sqrt{1 - v^2/c^2}\,\frac{x - x_0}{\xi}\Big)\Big],$$

    with the healing length $\xi$ and sound speed $c$ at the local density
    $n = |\psi(x_0)|^2$. A dark soliton ($v = 0$) has a node and a phase jump
    of $\pi$; a gray one moves with speed $v < c$, has a density dip
    $n v^2/c^2$ at its center and a smaller phase jump.

    Parameters
    ----------
    grid : Grid1d
        Grid with a condensate (``grid.g > 0``), e.g. the ground state.
    x0 : float
        Position of the soliton.
    v : float, optional
        Velocity of a gray soliton, $|v| < c$.
    """

    if grid.dim != 1 or grid.g <= 0:
        raise ValueError("dark solitons need a 1d grid with g > 0")
    x = grid.x_vals
    n0 = np.interp(x0, x, grid.density) / (np.sum(grid.density) * grid.dV)
    c = np.sqrt(grid.g * n0)
    if abs(v) >= c:
        raise ValueError(f"the soliton speed must be below the speed of sound c = {c:.4g}")
    root = np.sqrt(1 - (v / c) ** 2)
    grid.psi = grid.psi * (1j * v / c + root * np.tanh(root * (x - x0) * c))


class BrightSoliton1d(WavePacket):
    r"""Bright soliton of the attractive Gross-Pitaevskii (nonlinear
    Schrödinger) equation in free space, $g < 0$:

    $$\psi = A\,\mathrm{sech}\big(A\sqrt{|g|}\,(x - x_0)\big)\,e^{i p_0 x},\qquad
    A = \frac{N\sqrt{|g|}}{2},$$

    where $N$ is its norm. It moves with velocity $p_0$ without changing
    shape. Well separated solitons are combined with ``+``; each carries the
    fraction ``norm`` of the atoms, so their norms should add up to 1.

    Parameters
    ----------
    x0 : float
        Center.
    g : float
        Nonlinearity of the grid (negative).
    norm : float, optional
        Norm $N$ of this soliton, 1 for a single one.
    p0 : float, optional
        Momentum (velocity).
    phase : float, optional
        Constant phase, which matters when solitons collide.
    """

    def __init__(self, x0, g, norm=1.0, p0=0.0, phase=0.0):
        if g >= 0:
            raise ValueError("bright solitons need g < 0")
        self.x0, self.g, self.norm, self.p0, self.phase = float(x0), float(g), float(norm), float(p0), float(phase)
        self.amplitude = self.norm * np.sqrt(-self.g) / 2
        self.width = 1 / (self.amplitude * np.sqrt(-self.g))

    def psi(self, x):
        x = np.asarray(x)
        return self.amplitude / np.cosh((x - self.x0) / self.width) * np.exp(1j * (self.p0 * x + self.phase)) + 0.0j
