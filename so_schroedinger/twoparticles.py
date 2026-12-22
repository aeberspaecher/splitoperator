r"""Two particles in one dimension as one particle in two.

Two particles of equal mass on a line, with coordinates $x_1$ and $x_2$, have
the Hamiltonian

$$H = -\frac12\partial_{x_1}^2 - \frac12\partial_{x_2}^2 + V(x_1) + V(x_2) + W(x_1 - x_2),$$

which is that of a single particle in the plane $(x, y) = (x_1, x_2)$. A
:class:`~so_schroedinger.grid.Grid2d` with the same points in both directions
holds $\psi(x_1, x_2)$, and the split operator method works unchanged.
Bosons have $\psi(x_1, x_2) = \psi(x_2, x_1)$, fermions
$\psi(x_1, x_2) = -\psi(x_2, x_1)$; the Hamiltonian keeps either symmetry.

>>> pot = TwoParticlePotential(so.HarmOscPot(1.0), contact(g=2.0, width=0.1))
>>> grid = so.Grid2d(((-6, 6), (-6, 6)), 256, pot, ProductState(so.Gaussian1d(-1, 1, 0), so.Gaussian1d(1, 1, 0)))
>>> E0 = so.ground_state(grid, projector=bosons)
>>> one_body_density(grid), entanglement_entropy(grid)
"""

import numpy as np

from .potentials import FunctionPotential, Potential2d
from .wavepackets import WavePacket

__all__ = [
    "TwoParticlePotential",
    "ProductState",
    "contact",
    "symmetrize",
    "bosons",
    "fermions",
    "one_body_density",
    "pair_correlation",
    "schmidt_coefficients",
    "entanglement_entropy",
]


class TwoParticlePotential(Potential2d):
    r"""$V(x_1) + V(x_2) + W(x_1 - x_2)$ for two particles on a line, as a 2d
    potential with $(x, y) = (x_1, x_2)$."""

    def __init__(self, external=None, interaction=None):
        """Create a two-particle potential.

        Parameters
        ----------
        external : Potential1d, optional
            Potential V(x) acting on each particle.
        interaction : Potential1d, optional
            Interaction W(r) as a function of the distance r = x1 - x2; see
            also :func:`contact`.
        """

        self.external = external
        self.interaction = interaction
        self.is_time_dependent = any(p is not None and p.is_time_dependent for p in (external, interaction))

    def V(self, r, t):
        x1, x2 = r
        V = np.zeros(np.broadcast_shapes(np.shape(x1), np.shape(x2)), dtype=complex)
        if self.external is not None:
            V = V + self.external.V(x1, t) + self.external.V(x2, t)
        if self.interaction is not None:
            V = V + self.interaction.V(x1 - x2, t)
        return V


def contact(g, width):
    r"""A contact interaction $g\,\delta(r)$, smoothed to a normalized
    Gaussian of the given width, $g\,e^{-r^2/(2w^2)}/(\sqrt{2\pi}\,w)$. The
    width should span a few grid points."""

    return FunctionPotential(lambda r: g * np.exp(-(r**2) / (2 * width**2)) / (np.sqrt(2 * np.pi) * width))


class ProductState(WavePacket):
    r"""Two particles in the states $\phi_a$ and $\phi_b$:
    $\phi_a(x_1)\phi_b(x_2)$, or with ``exchange=+1`` (bosons) or ``-1``
    (fermions) the (anti)symmetrized
    $[\phi_a(x_1)\phi_b(x_2) \pm \phi_b(x_1)\phi_a(x_2)]/\sqrt2$, which is
    normalized for orthogonal $\phi_a$, $\phi_b$. If they overlap, the norm
    is $\sqrt{1 \pm |\langle\phi_a|\phi_b\rangle|^2}$: call
    ``grid.renormalize_psi()`` after creating the grid."""

    def __init__(self, a, b, exchange=0):
        """Create a two-particle product state.

        Parameters
        ----------
        a, b : WavePacket
            1d single-particle states.
        exchange : {0, +1, -1}, optional
            0: distinguishable particles, +1: bosons, -1: fermions.
        """

        self.a, self.b, self.exchange = a, b, int(exchange)

    def psi(self, r):
        x1, x2 = r
        psi = self.a.psi(x1) * self.b.psi(x2)
        if self.exchange:
            psi = (psi + self.exchange * self.b.psi(x1) * self.a.psi(x2)) / np.sqrt(2)
        return psi


def _check_square(psi):
    if psi.ndim != 2 or psi.shape[0] != psi.shape[1]:
        raise ValueError("two-particle wavefunctions need a square grid with the same points in x1 and x2")


def symmetrize(psi, sign=+1):
    r"""The part $[\psi(x_1, x_2) \pm \psi(x_2, x_1)]/2$ of a two-particle
    wavefunction that is symmetric (``sign=+1``) or antisymmetric
    (``sign=-1``) under exchange. Needs the same grid in $x_1$ and $x_2$."""

    psi = np.asarray(psi)
    _check_square(psi)
    return (psi + sign * psi.T) / 2


def bosons(psi):
    """Exchange-symmetric part of ``psi``; a ``projector`` for
    :func:`~so_schroedinger.eigenstates.ground_state`."""
    return symmetrize(psi, +1)


def fermions(psi):
    """Exchange-antisymmetric part of ``psi``; a ``projector`` for
    :func:`~so_schroedinger.eigenstates.ground_state`."""
    return symmetrize(psi, -1)


def _psi(grid, psi):
    psi = grid.psi if psi is None else np.asarray(psi)
    _check_square(psi)
    return psi


def one_body_density(grid, psi=None):
    r"""Density of one particle, $n(x) = \int|\psi(x, x_2)|^2\,\mathrm{d}x_2$,
    normalized to 1 for a normalized $\psi$ (for identical particles it is
    the same for both)."""

    return np.sum(np.abs(_psi(grid, psi)) ** 2, axis=1) * grid.dy


def pair_correlation(grid, psi=None):
    r"""Density of the distance $r = x_1 - x_2$,
    $P(r) = \int|\psi(x + r, x)|^2\,\mathrm{d}x$, on the grid of distances
    $r_j = j\,\Delta x$, $j = -(N-1), \dots, N-1$.

    Returns
    -------
    r, P : arrays
    """

    psi = _psi(grid, psi)
    rho = np.abs(psi) ** 2
    n = rho.shape[0]
    P = np.array([np.trace(rho, offset=-j) for j in range(-(n - 1), n)]) * grid.dx
    return np.arange(-(n - 1), n) * grid.dx, P


def schmidt_coefficients(grid, psi=None):
    r"""Schmidt coefficients $\lambda_i$ of $\psi(x_1, x_2) = \sum_i
    \sqrt{\lambda_i}\,u_i(x_1)\,v_i(x_2)$, from a singular value decomposition;
    they sum to 1 for a normalized $\psi$, and are the occupations of the
    natural orbitals."""

    psi = _psi(grid, psi)
    s = np.linalg.svd(psi * np.sqrt(grid.dx * grid.dy), compute_uv=False)
    return s**2


def entanglement_entropy(grid, psi=None):
    r"""Entanglement entropy $S = -\sum_i\lambda_i\ln\lambda_i$ between the two
    particles, from the Schmidt coefficients. Zero for a product state, $\ln 2$
    for an (anti)symmetrized product of two orthogonal orbitals."""

    lam = schmidt_coefficients(grid, psi)
    lam = lam[lam > 1e-15] / np.sum(lam)
    return float(-np.sum(lam * np.log(lam)))
