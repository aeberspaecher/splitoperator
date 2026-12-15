r"""Floquet analysis of time-periodic Hamiltonians.

For $H(t + T) = H(t)$ the one-period propagator $U = U(t_0 + T, t_0)$
determines the stroboscopic dynamics: after $n$ periods $\psi = U^n\psi_0$.
Its eigenvalues are $e^{-i\varepsilon T}$, with the *quasienergies*
$\varepsilon$ defined modulo the drive frequency $\omega = 2\pi/T$, and its
eigenvectors are the *Floquet states*, which return to themselves after
every period up to the phase $e^{-i\varepsilon T}$. Quasienergies play the
role of energies for driven systems: avoided and exact crossings of
quasienergies explain, e.g., coherent destruction of tunneling, dynamical
stabilization (the Kapitza pendulum) and dynamical localization (the kicked
rotor).

:func:`floquet_states` builds $U$ by propagating a set of basis states
over one period with the split operator method and diagonalizes it. The
basis is the whole grid by default (exact, but one propagation per grid
point) or a truncated set, typically the lowest eigenstates of the undriven
Hamiltonian from :func:`so_schroedinger.diagonalize`.
"""

import numpy as np

from .timeprop import SplitOperator

__all__ = ["floquet_states", "fold_quasienergy", "floquet_populations"]


def fold_quasienergy(energy, omega):
    r"""Map energies into the first Floquet zone $[-\omega/2, \omega/2)$.

    Parameters
    ----------
    energy : float or array
        Energies or quasienergies.
    omega : float
        Drive frequency $2\pi/T$.

    Returns
    -------
    float or array
        $\varepsilon$ with $-\omega/2 \le \varepsilon < \omega/2$ and
        $\varepsilon \equiv E \bmod \omega$.
    """
    return np.mod(np.asarray(energy) + omega / 2, omega) - omega / 2


def floquet_states(grid, period, n_steps, basis=None, propagator=None, return_eigenvalues=False):
    r"""Quasienergies and Floquet states from the one-period propagator.

    Each basis state is propagated from ``grid.t`` over one period in
    ``n_steps`` steps; the overlaps give the matrix of $U$ in the basis,
    whose eigenvalues $\lambda_n = e^{-i\varepsilon_n T}$ and eigenvectors
    give quasienergies and Floquet states at time ``grid.t``. The grid is
    left as it was (``grid.psi`` and ``grid.t`` are restored).

    In a truncated basis $U$ is not exactly unitary: $|\lambda_n| < 1$
    measures how much of state $n$ leaves the basis during a period (or is
    absorbed, if the grid has an absorber). States with $|\lambda_n|$ well
    below 1 are not converged; enlarge the basis.

    Parameters
    ----------
    grid : Grid object
        A grid with a potential that is periodic in time with period
        ``period``. Any dimension and multi-component grids work; the
        nonlinear term must be zero (``g = 0``).
    period : float
        Period $T$ of the drive.
    n_steps : int
        Time steps per period.
    basis : sequence of arrays, optional
        Orthonormal states on the grid (each shaped like ``grid.psi``), e.g.
        the lowest eigenstates of the undriven system. Default: all grid
        points, which gives the exact one-period propagator of the grid at
        the cost of one propagation per point.
    propagator : Propagator, optional
        Default: ``SplitOperator()``. Use a higher ``order`` for accurate
        quasienergies with few steps per period.
    return_eigenvalues : bool, optional
        Also return the eigenvalues $\lambda_n$ of $U$.

    Returns
    -------
    quasienergies : array
        $\varepsilon_n$ in $[-\omega/2, \omega/2)$, sorted ascending.
    states : array
        ``states[n]`` is the normalized Floquet state $n$ at time ``grid.t``.
    eigenvalues : array, if ``return_eigenvalues``
        $\lambda_n$, in the same order.
    """

    if grid.is_nonlinear:
        raise ValueError("Floquet states need a linear Hamiltonian (g = 0).")
    propagator = SplitOperator() if propagator is None else propagator
    n_steps = int(n_steps)
    dt = period / n_steps
    shape = np.shape(grid.psi)
    if basis is None:
        size = int(np.prod(shape))
        basis = (np.eye(size, dtype=grid.dtype)[i].reshape(shape) / np.sqrt(grid.dV) for i in range(size))
    basis = [np.asarray(b, dtype=grid.dtype) for b in basis]
    B = np.array([b.ravel() for b in basis]).T  # columns are the basis states

    psi_saved, t0 = grid.psi.copy(), grid.t
    u_basis = np.empty_like(B)
    try:
        for i, b in enumerate(basis):
            grid.psi = b
            grid.t = t0
            propagator.propagate(grid, dt, n_steps)
            u_basis[:, i] = np.asarray(grid.psi).ravel()
    finally:
        grid.psi, grid.t = psi_saved, t0
        if grid.update_pot:
            grid.update_potential(t0)

    u_matrix = B.conj().T @ u_basis * grid.dV  # matrix elements <b_m|U|b_n>
    eigenvalues, vectors = np.linalg.eig(u_matrix)
    omega = 2 * np.pi / period
    quasienergies = fold_quasienergy(-np.angle(eigenvalues) / period, omega)
    order = np.argsort(quasienergies)
    states = (B @ vectors[:, order]).T.reshape((-1, *shape))
    norms = np.sqrt(np.sum(np.abs(states) ** 2, axis=tuple(range(1, states.ndim))) * grid.dV)
    states = states / norms.reshape((-1,) + (1,) * len(shape))
    if return_eigenvalues:
        return quasienergies[order], states, eigenvalues[order]
    return quasienergies[order], states


def floquet_populations(grid, states, psi=None):
    r"""Weights $|\langle u_n|\psi\rangle|^2$ of a state in the Floquet states.

    Floquet states of a unitary $U$ are orthogonal, so the weights sum to 1
    if the basis was complete enough. A state with a single large weight
    evolves stroboscopically like a stationary state.

    Parameters
    ----------
    grid : Grid object
        The grid the states live on.
    states : array
        Floquet states, as returned by :func:`floquet_states`.
    psi : array, optional
        The state to decompose. Default: ``grid.psi``.

    Returns
    -------
    array
        One weight per Floquet state.
    """
    psi = grid.psi if psi is None else psi
    psi = np.asarray(psi).ravel()
    return np.abs(np.asarray(states).reshape(len(states), -1).conj() @ psi * grid.dV) ** 2
