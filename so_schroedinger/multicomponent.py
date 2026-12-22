r"""Multi-component wavefunctions: spin and internal states.

A particle with $n$ internal states (a spin, or electronic states of a
molecule) has a wavefunction with $n$ components, $\psi_i(\mathbf{r})$, and
a potential that is an $n\times n$ Hermitian matrix at each point,

$$i\partial_t\psi_i = -\tfrac12\nabla^2\psi_i + \sum_j V_{ij}(\mathbf{r}, t)\,\psi_j .$$

The kinetic step acts on each component separately, and the potential step
applies the matrix exponential $e^{-iV\Delta t}$ at each grid point, from a
diagonalization of $V$; both are exact, so the split operator method keeps
its order. This covers Landau-Zener transitions between crossing potential
curves, Stern-Gerlach splitting, conical intersections and spin-orbit
coupling (with a momentum-independent coupling).

>>> V = MatrixPotential([[so.LinearPotential1d(0.1), 0.05],
...                      [None, so.LinearPotential1d(-0.1)]])  # None: Hermitian conjugate
>>> grid = MultiGrid1d((-100, 100), 2048, V, [so.Gaussian1d(-40, 5, 2), None])
>>> so.SplitOperator().propagate(grid, 0.05, 2000)
>>> grid.populations()  # probability in each component

Grids, propagators, imaginary time (``so.ground_state``) and
``so.diagonalize`` work with these grids, as do analyzers that use the total
density, like ``Observables`` and ``IntegratedDensity``.

A mixture of condensates, or a spinor condensate with density-density
interactions, adds the mean field of a symmetric interaction matrix $g_{ij}$,

$$i\partial_t\psi_i = \Big[-\tfrac12\nabla^2 + \sum_j g_{ij}|\psi_j|^2\Big]\psi_i
+ \sum_j V_{ij}\psi_j ,$$

with ``g=[[g11, g12], [g12, g22]]`` on the grid and $\psi$ normalized to 1 in
total (so the $g_{ij}$ include the atom number). The potential step is then
split symmetrically into half steps of the interaction, which keep each
$|\psi_i|$ and are exact, around the step of the potential matrix, so the
method stays second order also with a coupling between the components.

A kinetic energy that couples the components, $T_{ij}(\mathbf k)$, such as
spin-orbit coupling or the Dirac Hamiltonian, is given as a function of the
wavenumbers with ``kinetic=``; :func:`spin_orbit_kinetic` and
:func:`dirac_kinetic` build the common ones. The kinetic step then applies
the matrix exponential $e^{-iT(\mathbf k)\Delta t}$ at each $\mathbf k$,
again exactly.
"""

import numpy as np

from .grid import Grid1d, Grid2d
from .potentials import ConstantPotential, Potential
from .timeprop import _limit_growth

__all__ = ["MatrixPotential", "MultiGrid1d", "MultiGrid2d", "pauli", "spin_orbit_kinetic", "dirac_kinetic"]

#: Pauli matrices $\sigma_x, \sigma_y, \sigma_z$ (and the identity as ``pauli[0]``)
pauli = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)


def _with_pauli(coefficients, shape):
    """sum_a c_a sigma_a for coefficient arrays c_0..c_3, shape (2, 2) + shape."""
    out = np.zeros((2, 2) + shape, dtype=complex)
    for a, c in enumerate(coefficients):
        if c is not None:
            out += pauli[a].reshape((2, 2) + (1,) * len(shape)) * c
    return out


def spin_orbit_kinetic(k_recoil):
    r"""Kinetic energy of Raman-induced spin-orbit coupling in 1d,
    $T(k) = \frac12(k + k_R\sigma_z)^2$ (Lin, Jimenez-Garcia and Spielman,
    Nature 471, 83 (2011)): the two states have their parabolas displaced by
    $\mp k_R$. Add the Raman coupling $\frac\Omega2\sigma_x$ and a detuning
    $\frac\delta2\sigma_z$ in the :class:`MatrixPotential`."""

    def kinetic(k):
        k = np.asarray(k)
        return _with_pauli([(k**2 + k_recoil**2) / 2, None, None, k_recoil * k], k.shape)

    return kinetic


def dirac_kinetic(c=1.0, mass=1.0):
    r"""Dirac Hamiltonian of a free particle with the speed of light $c$ and
    mass $m$: $c\,k\,\sigma_x + mc^2\sigma_z$ in 1d and
    $c(k_x\sigma_x + k_y\sigma_y) + mc^2\sigma_z$ in 2d (e.g. graphene
    with a gap). Its spectrum $\pm\sqrt{c^2k^2 + m^2c^4}$ has a negative
    branch, so it has no ground state: use it for real time propagation."""

    def kinetic(k):
        if isinstance(k, tuple):
            kx, ky = np.asarray(k[0]), np.asarray(k[1])
            shape = np.broadcast(kx, ky).shape
            return _with_pauli([None, c * kx, c * ky, np.full(shape, mass * c**2)], shape)
        k = np.asarray(k)
        return _with_pauli([None, c * k, None, np.full(k.shape, mass * c**2)], k.shape)

    return kinetic


class MatrixPotential(Potential):
    r"""A Hermitian $n\times n$ potential matrix $V_{ij}(\mathbf{r}, t)$.

    ``V(r, t)`` returns an array of shape ``(n, n) + shape(r)``.

    Parameters
    ----------
    entries : nested list
        ``entries[i][j]`` is a :class:`~so_schroedinger.potentials.Potential`,
        a number, or None. Below the diagonal, None means the Hermitian
        conjugate of ``entries[j][i]``; on or above it, None means zero.
        Diagonal entries must be real.
    """

    def __init__(self, entries):
        n = len(entries)
        if any(len(row) != n for row in entries):
            raise ValueError("the potential matrix must be square")
        self.n = n
        self._entries = [[self._wrap(entries[i][j]) for j in range(n)] for i in range(n)]
        self.is_time_dependent = any(e is not None and e.is_time_dependent for row in self._entries for e in row)

    @staticmethod
    def _wrap(entry):
        if entry is None or isinstance(entry, Potential):
            return entry
        if np.isscalar(entry):
            return ConstantPotential(entry) if np.isreal(entry) else _ComplexConstant(entry)
        raise TypeError("matrix entries must be potentials, numbers or None")

    def V(self, r, t):
        shape = np.shape(r[0]) if isinstance(r, tuple) else np.shape(r)
        out = np.zeros((self.n, self.n) + shape, dtype=complex)
        for i in range(self.n):
            for j in range(self.n):
                entry = self._entries[i][j]
                if entry is not None:
                    out[i, j] = entry.V(r, t)
                elif i > j and self._entries[j][i] is not None:
                    out[i, j] = np.conj(self._entries[j][i].V(r, t))
        return out

    @classmethod
    def spin_half(cls, field, scalar=None):
        r"""A spin-1/2 in a field, $V = V_0 + \mathbf{B}(\mathbf{r}, t)\cdot\boldsymbol{\sigma}$.

        Parameters
        ----------
        field : tuple of three Potentials or numbers (or None)
            Components $B_x, B_y, B_z$ (in energy units, i.e. including the
            magnetic moment).
        scalar : Potential, optional
            Spin-independent potential $V_0$.
        """

        bx, by, bz = (cls._wrap(b) for b in field)
        return _SpinHalf(bx, by, bz, cls._wrap(scalar))


class _ComplexConstant(Potential):
    is_time_dependent = False

    def __init__(self, value):
        self.value = complex(value)

    def V(self, r, t):
        shape = np.shape(r[0]) if isinstance(r, tuple) else np.shape(r)
        return np.full(shape, self.value)


class _SpinHalf(MatrixPotential):
    def __init__(self, bx, by, bz, scalar):
        self.n = 2
        self._field = (bx, by, bz)
        self._scalar = scalar
        self.is_time_dependent = any(p is not None and p.is_time_dependent for p in (bx, by, bz, scalar))

    def V(self, r, t):
        shape = np.shape(r[0]) if isinstance(r, tuple) else np.shape(r)
        out = np.zeros((2, 2) + shape, dtype=complex)
        for sigma, b in zip(pauli[1:], self._field, strict=True):
            if b is not None:
                out += np.multiply.outer(sigma, np.real(b.V(r, t)))
        if self._scalar is not None:
            out += np.multiply.outer(pauli[0], np.real(self._scalar.V(r, t)))
        return out


class _MultiComponent:
    """Shared code of the multi-component grids: psi has shape (n, ...)."""

    def _set_interaction(self, g):
        n = self._potential.n
        if g is None:
            self.interaction = None
            return
        g = np.asarray(g, dtype=float)
        if g.ndim == 0:
            g = np.full((n, n), float(g))
        if g.shape != (n, n) or not np.allclose(g, g.T):
            raise ValueError(f"g must be a symmetric {n}x{n} matrix")
        self.interaction = g

    def _initialize(self):
        n = self._potential.n
        self.n_components = n
        self.fft_axes = tuple(range(1, self.dim + 1))
        self.kinetic_matrix = None
        if self._kinetic_fn is not None:
            k = self.k_vals if self.dim == 1 else (self.kx_vals[:, None], self.ky_vals[None, :])
            shape = np.shape(self.k_squared)
            T = np.asarray(self._kinetic_fn(k), dtype=complex)
            T = np.broadcast_to(T, (n, n) + shape).copy()
            if not np.allclose(T, np.conj(np.swapaxes(T, 0, 1))):
                raise ValueError("the kinetic matrix must be Hermitian")
            self.kinetic_matrix = T
            self._kinetic_propagators = {}
        if self._absorber is not None:
            self._absorber0 = np.asarray(self._absorber.V(self._r, 0.0), dtype=complex)
        else:
            self._absorber0 = 0.0
        self.update_potential(0.0)
        shape = np.shape(self._r[0]) if isinstance(self._r, tuple) else np.shape(self._r)
        if isinstance(self._psi0, np.ndarray):
            psi = np.asarray(self._psi0, dtype=complex)
            if psi.shape != (n,) + shape:
                raise ValueError(f"psi0 must have shape {(n,) + shape}")
        else:
            if len(self._psi0) != n:
                raise ValueError(f"psi0 needs one wavepacket (or None) for each of the {n} components")
            psi = np.zeros((n,) + shape, dtype=complex)
            for i, packet in enumerate(self._psi0):
                if packet is not None:
                    psi[i] = packet.psi(self._r)
        self.psi = psi

    def update_potential(self, t):
        """Update the potential matrix for time $t$."""

        V = np.asarray(self._potential.V(self._r, t), dtype=complex)
        self._pot = V
        self._pot_t = t
        self._propagators = {}

    @property
    def V(self):
        r"""Current potential matrix, shape ``(n, n) + grid shape`` (without the
        absorber)."""
        return self._pot

    @property
    def density(self):
        r"""Total probability density $\sum_i|\psi_i|^2$."""
        return np.sum(np.abs(self._psi) ** 2, axis=0)

    @property
    def is_nonlinear(self):
        """Whether the grid has an interaction matrix."""
        return self.interaction is not None

    def component_density(self, i):
        r"""Probability density $|\psi_i|^2$ of component ``i``."""
        return np.abs(self._psi[i]) ** 2

    def populations(self):
        r"""Probabilities $\int|\psi_i|^2\,\mathrm{d}V$ of the components."""
        return np.sum(np.abs(self._psi) ** 2, axis=tuple(range(1, self._psi.ndim))) * self.dV

    def adiabatic_populations(self):
        r"""Probabilities in the local eigenstates of the potential matrix
        (the adiabatic states), lowest first."""
        _, vecs = np.linalg.eigh(np.moveaxis(self._pot, (0, 1), (-2, -1)))
        psi = np.moveaxis(self._psi, 0, -1)
        amplitudes = np.einsum("...ji,...j->...i", np.conj(vecs), psi)
        return np.sum(np.abs(amplitudes) ** 2, axis=tuple(range(amplitudes.ndim - 1))) * self.dV

    def expectation_interaction(self):
        r"""Mean field energy $\frac12\sum_{ij}g_{ij}\int|\psi_i|^2|\psi_j|^2\,\mathrm{d}V$,
        for $\psi$ normalized to 1; zero without an interaction matrix."""
        if self.interaction is None:
            return 0.0
        rho = np.abs(self._psi) ** 2
        flat = rho.reshape(rho.shape[0], -1)
        overlaps = flat @ flat.T * self.dV
        return 0.5 * np.sum(self.interaction * overlaps) / (np.sum(rho) * self.dV) ** 2

    def apply_kinetic(self, psi):
        r"""$T\psi$, with the kinetic matrix if there is one."""
        Psi = np.fft.fftn(psi, axes=self.fft_axes)
        if self.kinetic_matrix is None:
            return np.fft.ifftn(self.k_squared / 2 * Psi, axes=self.fft_axes)
        return np.fft.ifftn(np.einsum("ij...,j...->i...", self.kinetic_matrix, Psi), axes=self.fft_axes)

    def kinetic_propagator(self, dt):
        r"""The matrices $e^{-iT(\mathbf k)\Delta t}$, shape ``k shape + (n, n)``; cached per ``dt``."""
        if dt not in self._kinetic_propagators:
            w, vecs = np.linalg.eigh(np.moveaxis(self.kinetic_matrix, (0, 1), (-2, -1)))
            factor = np.einsum("...ik,...k,...jk->...ij", vecs, np.exp(-1j * w * dt), np.conj(vecs))
            self._kinetic_propagators[dt] = factor.astype(self.dtype)
        return self._kinetic_propagators[dt]

    def apply_kinetic_step(self, dt):
        """Apply $e^{-iT\\Delta t}$ in momentum space."""
        Psi = np.fft.fftn(self._psi, axes=self.fft_axes)
        Psi = np.moveaxis(np.einsum("...ij,j...->...i", self.kinetic_propagator(dt), Psi), -1, 0)
        self._psi = np.fft.ifftn(Psi, axes=self.fft_axes)

    def expectation_kinetic(self):
        if self.kinetic_matrix is not None:
            return np.real(np.sum(np.conj(self._psi) * self.apply_kinetic(self._psi))) / np.sum(np.abs(self._psi) ** 2)
        rho_k = np.abs(np.fft.fftn(self._psi, axes=self.fft_axes)) ** 2
        return np.sum(self.k_squared / 2.0 * rho_k) / np.sum(rho_k)

    def expectation_potential(self):
        """$\\langle\\psi|V|\\psi\\rangle$ (without the absorber)."""
        Vpsi = np.einsum("ij...,j...->i...", self._pot, self._psi)
        return np.real(np.sum(np.conj(self._psi) * Vpsi)) / np.sum(np.abs(self._psi) ** 2)

    def apply_potential(self, psi):
        r"""$V\psi$ at the current time, e.g. for ``so.diagonalize``."""
        return np.einsum("ij...,j...->i...", self._pot, psi)

    def potential_propagator(self, dt, limit_growth=False):
        r"""The matrices $e^{-iV\Delta t}$ (times the absorber factor) at all
        grid points, shape ``grid shape + (n, n)``; cached per ``dt``.
        ``limit_growth`` limits the amplification by the absorber in a
        backward substep, as in :class:`~so_schroedinger.timeprop.SplitOperator`."""

        key = (dt, limit_growth)
        if key not in self._propagators:
            w, vecs = np.linalg.eigh(np.moveaxis(self._pot, (0, 1), (-2, -1)))
            phases = np.exp(-1j * w * dt)
            factor = np.einsum("...ik,...k,...jk->...ij", vecs, phases, np.conj(vecs))
            if np.any(self._absorber0 != 0):
                exponent = -1j * np.asarray(self._absorber0) * dt
                if limit_growth:
                    exponent = _limit_growth(exponent)
                factor = factor * np.exp(exponent)[..., None, None]
            self._propagators[key] = factor.astype(self.dtype)
        return self._propagators[key]

    def apply_potential_step(self, dt, limit_growth=False):
        """Multiply psi by $e^{-iV\\Delta t}$ at each grid point; with an
        interaction matrix, between two half steps of the mean field."""
        imaginary = np.imag(dt) != 0.0
        if self.interaction is not None:
            half = self._interaction_factor(dt / 2)
            self._psi = self._psi * half
        factor = self.potential_propagator(dt, limit_growth)
        self._psi = np.moveaxis(np.einsum("...ij,j...->...i", factor, self._psi), -1, 0)
        if self.interaction is not None:
            # real time: the mean field of the new densities, which makes the step symmetric;
            # imaginary time: the same factor again, as for a single component
            self._psi = self._psi * (half if imaginary else self._interaction_factor(dt / 2))

    def _interaction_factor(self, dt):
        rho = np.abs(self._psi) ** 2
        if np.imag(dt) != 0.0:  # imaginary time: the mean field of the normalized state
            rho /= np.sum(rho) * self.dV
        mean_field = np.einsum("ij,j...->i...", self.interaction, rho)
        return np.exp(-1j * mean_field * dt).astype(self.dtype, copy=False)


class MultiGrid1d(_MultiComponent, Grid1d):
    r"""A 1d grid for an $n$-component wavefunction ``psi[i, x]``.

    Parameters
    ----------
    size, grid_samples : as for :class:`~so_schroedinger.grid.Grid1d`
    potential : MatrixPotential
        The $n\times n$ potential matrix.
    psi0 : sequence or array
        One wavepacket (or None for an empty component) per component, or an
        array of shape ``(n, N)``.
    absorber : Potential, optional
        A scalar absorber acting on all components.
    dtype : complex dtype, optional
    g : array, optional
        Symmetric $n\times n$ interaction matrix $g_{ij}$ of a condensate
        mixture (a number means the same value for all pairs); None for no
        interaction.
    kinetic : callable, optional
        ``kinetic(k)`` returns the Hermitian kinetic matrix $T_{ij}(k)$,
        shape ``(n, n) + k.shape``, replacing $k^2/2$ on every component; in
        2d it is called with ``k = (kx, ky)``. See :func:`spin_orbit_kinetic`
        and :func:`dirac_kinetic`.
    """

    def __init__(self, size, grid_samples, potential, psi0, absorber=None, dtype=np.complex128, g=None, kinetic=None):
        if not isinstance(potential, MatrixPotential):
            raise TypeError("a MultiGrid needs a MatrixPotential")
        self._potential = potential
        self._set_interaction(g)
        self._kinetic_fn = kinetic
        super().__init__(size, grid_samples, potential, psi0, absorber, dtype)


class MultiGrid2d(_MultiComponent, Grid2d):
    r"""A 2d grid for an $n$-component wavefunction ``psi[i, x, y]``; see
    :class:`MultiGrid1d`."""

    def __init__(self, size, grid_samples, potential, psi0, absorber=None, dtype=np.complex128, g=None, kinetic=None):
        if not isinstance(potential, MatrixPotential):
            raise TypeError("a MultiGrid needs a MatrixPotential")
        self._potential = potential
        self._set_interaction(g)
        self._kinetic_fn = kinetic
        super().__init__(size, grid_samples, potential, psi0, absorber, dtype)
