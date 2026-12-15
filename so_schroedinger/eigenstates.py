r"""Eigenstates from imaginary time evolution or direct diagonalization.

Propagating in imaginary time, $\Delta t = -i\tau$, damps each eigenstate
as $e^{-E_n\tau}$, so any start state relaxes to the ground state. Excited
states follow by repeatedly projecting out the states found before
(Gram-Schmidt), which leaves the lowest remaining state to survive.

For many states at once, :func:`diagonalize` finds the lowest eigenvalues
of the grid Hamiltonian (with the same spectral kinetic energy) by the
Lanczos method of ``scipy.sparse.linalg.eigsh``, which needs only products of
$H$ with vectors.
"""

import logging

import numpy as np

from .timeprop import SplitOperator

# list of exported names:
__all__ = ["ground_state", "lowest_eigenstates", "diagonalize"]

log = logging.getLogger(__name__)


def lowest_eigenstates(
    grid, n_states, dt=0.01, tol=1e-10, max_steps=100_000, check_every=20, rng=None, projector=None, start=None
):
    r"""Find the lowest eigenstates by imaginary time evolution.

    Each state starts from random noise, which overlaps with every
    eigenstate, and is propagated in imaginary time. Every ``check_every``
    steps the states found before are projected out and the state is
    renormalized. A state counts as converged when its energy
    $\langle H\rangle$ changes by less than ``tol`` (relative to
    $\max(1, |E|)$) between two checks.

    The states are eigenstates of the split operator propagator, which
    differ from the exact ones by $O(\Delta t^2)$; the energies are
    variational and accurate to $O(\Delta t^4)$. Convergence is slow for
    nearly degenerate states: the error decays as $e^{-(E_{n+1}-E_n)\tau}$.

    Parameters
    ----------
    grid : Grid object
        Grid with a time-independent potential. Afterwards ``grid.psi`` holds
        the ground state; ``grid.t`` is unchanged.
    n_states : int
        Number of states.
    dt : float, optional
        Imaginary time step $\tau$.
    tol : float, optional
        Convergence tolerance for the energy; for a complex64 grid it is at
        least ``10 * numpy.finfo(numpy.float32).eps``, about 1e-6.
    max_steps : int, optional
        Maximum number of steps per state; a warning is logged if a state
        has not converged by then.
    check_every : int, optional
        Steps between projections and convergence checks.
    rng : numpy.random.Generator or int, optional
        Random generator or seed for the start states.
    projector : callable, optional
        ``projector(psi)`` returns the part of ``psi`` in a symmetry sector,
        e.g. :func:`so_schroedinger.twoparticles.symmetrize` for bosons or
        fermions, or ``lambda psi: (psi - psi[::-1]) / 2`` for odd states on
        a grid symmetric about 0. It is applied to each start state and at
        every check, so only states of that symmetry are found.
    start : array, optional
        Start state for the ground state instead of random noise, e.g. a
        guess such as the Thomas-Fermi profile of a condensate
        (:func:`so_schroedinger.bec.thomas_fermi`), which speeds up the
        convergence.

    Returns
    -------
    energies : array
        Energies $E_0 \le E_1 \le \dots$
    states : list of arrays
        Normalized, mutually orthogonal eigenstates.
    """

    if grid.update_pot:
        raise ValueError("Eigenstates need a time-independent potential.")
    if (grid.is_nonlinear or getattr(grid, "interaction", None) is not None) and n_states > 1:
        raise ValueError("With a nonlinearity g, only the ground state can be found (use ground_state).")

    rng = np.random.default_rng(rng)
    tol = max(tol, 10 * np.finfo(grid.psi.dtype).eps)
    prop = SplitOperator()
    tau = -1j * abs(dt)
    t_start = grid.t
    shape = np.shape(grid.psi)
    energies, states = [], []

    for n in range(int(n_states)):
        if n == 0 and start is not None:
            grid.psi = np.array(start, dtype=complex)
        else:
            grid.psi = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        _project_out(grid, states, projector)
        E_last, steps = np.inf, 0
        while True:
            prop.propagate(grid, tau, check_every)
            steps += check_every
            _project_out(grid, states, projector)
            E = grid.energy()
            if abs(E - E_last) < tol * max(1.0, abs(E)):
                break
            if steps >= max_steps:
                log.warning("State %d not converged after %d steps (last change %g).", n, steps, abs(E - E_last))
                break
            E_last = E
        log.info("E_%d = %s after %d steps", n, E, steps)
        energies.append(E)
        states.append(grid.psi.copy())

    grid.psi = states[0].copy()
    grid.t = t_start
    return np.array(energies), states


def ground_state(grid, dt=0.01, tol=1e-10, max_steps=100_000, rng=None, projector=None, start=None):
    r"""Relax ``grid.psi`` to the ground state by imaginary time evolution.

    See :func:`lowest_eigenstates` for the parameters. With a nonlinearity
    $g$ on the grid, this is the ground state of the Gross-Pitaevskii
    equation, and the returned energy is the value of the energy functional;
    ``grid.chemical_potential()`` gives $\mu$.

    Returns
    -------
    E0 : float
        Ground state energy; ``grid.psi`` holds the ground state.
    """

    energies, _ = lowest_eigenstates(
        grid, 1, dt=dt, tol=tol, max_steps=max_steps, rng=rng, projector=projector, start=start
    )
    return energies[0]


def _project_out(grid, states, projector=None):
    """Remove the components along ``states`` from ``grid.psi`` (and those
    outside the symmetry sector of ``projector``) and renormalize
    (Gram-Schmidt, done twice for numerical stability)."""

    psi = grid.psi if projector is None else projector(grid.psi)
    for _ in range(2):
        for phi in states:
            psi = psi - np.sum(np.conj(phi) * psi) * grid.dV * phi
    grid.psi = psi
    grid.renormalize_psi()


def diagonalize(grid, n_states, tol=1e-10, return_states=True):
    r"""The lowest eigenvalues and eigenstates of the grid Hamiltonian
    $H = T + V$, with $T$ applied by FFT as in the propagation, from the
    Lanczos method (``scipy.sparse.linalg.eigsh``).

    This is much faster than imaginary time evolution when many states are
    needed, e.g. hundreds of billiard levels for spectral statistics. The
    potential must be real and time-independent; an absorber is ignored.

    Lanczos may miss one copy of an exactly degenerate eigenvalue; for
    symmetric systems, check the multiplicities or split the symmetry
    classes (e.g. with an odd potential trick or a desymmetrized domain).

    Note that the split operator propagator with a finite time step has
    slightly different eigenvalues, by $O(\Delta t^2)$, which can be
    noticeable for steep walls.

    Parameters
    ----------
    grid : Grid object
        Grid with a time-independent potential.
    n_states : int
        Number of states.
    tol : float, optional
        Relative accuracy of the eigenvalues, passed on to ``eigsh``.
    return_states : bool, optional
        Also return the eigenstates.

    Returns
    -------
    energies : array
        $E_0 \le E_1 \le \dots$
    states : array, if ``return_states``
        ``states[n]`` is the normalized eigenstate $n$ on the grid (real,
        unless the Hamiltonian is complex, as with a rotation, a magnetic
        field or a complex matrix potential).
    """

    import scipy.fft
    from scipy.sparse.linalg import LinearOperator, eigsh

    if grid.update_pot:
        raise ValueError("Eigenstates need a time-independent potential.")
    if grid.is_nonlinear or getattr(grid, "interaction", None) is not None:
        raise ValueError("diagonalize needs a linear Hamiltonian (g = 0).")
    shape = np.shape(grid.psi)
    size = int(np.prod(shape))
    half_k2 = grid.k_squared / 2.0
    axes = getattr(grid, "fft_axes", None)
    if getattr(grid, "n_components", 1) > 1:
        # matrix potential: complex Hermitian unless all entries are real
        complex_terms = getattr(grid, "kinetic_matrix", None) is not None or getattr(grid, "lz_coefficient", 0.0)
        real = not (np.any(np.imag(grid.V)) or complex_terms)
        dtype = float if real else complex

        def apply_v(v):
            return grid.apply_potential(v).real if real else grid.apply_potential(v)
    else:
        V = np.real(np.asarray(grid.V) - grid._absorber0)
        dtype = float

        def apply_v(v):
            return V * v

    lz = getattr(grid, "lz_coefficient", 0.0)
    if lz:
        dtype = complex  # -w L_z is imaginary in position space

    custom_kinetic = getattr(grid, "kinetic_matrix", None) is not None
    if custom_kinetic:
        dtype = complex  # e.g. spin-orbit coupling: complex in position space

    def apply_h(v):
        v = v.reshape(shape)
        if custom_kinetic:
            kinetic = grid.apply_kinetic(v)
        else:
            kinetic = scipy.fft.ifftn(half_k2 * scipy.fft.fftn(v, axes=axes, workers=-1), axes=axes, workers=-1)
        hv = (kinetic.real if dtype is float else kinetic) + apply_v(v)
        if lz:
            hv = hv - lz * grid.apply_lz(v)
        return hv.ravel()

    op = LinearOperator((size, size), matvec=apply_h, dtype=dtype)
    # Lanczos can miss copies of degenerate eigenvalues at the upper end of
    # the requested range, so ask for some more and drop them
    n = int(n_states)
    k = min(n + max(10, n // 5), size - 2)
    result = eigsh(op, k=k, which="SA", tol=tol, return_eigenvectors=return_states)
    if not return_states:
        return np.sort(result)[:n]
    energies, vectors = result
    order = np.argsort(energies)[:n]
    states = vectors[:, order].T.reshape((len(order),) + shape) / np.sqrt(grid.dV)
    return energies[order], states
