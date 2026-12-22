r"""Other propagators, to compare with the split operator method.

All of them propagate $\psi$ on the same grids as
:class:`~so_schroedinger.timeprop.SplitOperator`, with the same
``propagate(grid, dt, n_steps, callback=None, every=1)`` call, in real time,
for linear single-component grids without rotation:

- :class:`CrankNicolson`: $(1 + iH\Delta t/2)\,\psi(t + \Delta t) = (1 -
  iH\Delta t/2)\,\psi(t)$ with a finite-difference Laplacian, in 1d. Unitary
  and second order in time, but the three-point Laplacian is only second
  order in space.
- :class:`Chebyshev`: the expansion of $e^{-iH\Delta t}$ in Chebyshev
  polynomials of the spectrally applied $H$ (Tal-Ezer and Kosloff, J. Chem.
  Phys. **81**, 3967 (1984)); exact to machine precision for any step,
  if $H$ does not depend on time.
- :class:`Lanczos`: the short iterative Lanczos method (Park and Light,
  J. Chem. Phys. **85**, 5870 (1986)), which builds a small Krylov space of
  $H$ in each step and exponentiates $H$ there.

A time-dependent potential is taken at the middle of each step (the
exponential midpoint rule), which is second order in $\Delta t$. Each
propagator counts its applications of $H$ (or solves, for Crank-Nicolson) in
``n_hamiltonian``, a measure of the cost.

:class:`Lanczos` and :class:`Magnus4` need a Hermitian $H$ and reject grids
with an absorber. :class:`Chebyshev` handles absorbers that are weak compared
to the spectral range of $H$ and raises an error for stronger ones.
"""

import numpy as np
import scipy.fft
import scipy.sparse
import scipy.sparse.linalg
from scipy.linalg import eigh_tridiagonal
from scipy.special import jv

__all__ = ["CrankNicolson", "Chebyshev", "Lanczos", "Magnus4"]


def _check(grid, dt):
    if np.imag(dt) != 0.0:
        raise ValueError("these propagators work in real time only")
    if grid.is_nonlinear or getattr(grid, "n_components", 1) > 1 or getattr(grid, "lz_coefficient", 0.0):
        raise ValueError("these propagators need a linear single-component grid without rotation")


def _check_hermitian(V):
    if np.any(np.imag(V)):
        raise ValueError("this propagator needs a real potential: with an absorber, use SplitOperator or Chebyshev")


class _Propagator:
    def __init__(self):
        self.n_hamiltonian = 0

    def propagate(self, grid, dt, n_steps, callback=None, every=1):
        """Do ``n_steps`` steps of length ``dt``; ``callback(grid)`` after
        every ``every`` steps."""
        _check(grid, dt)
        callbacks = [] if callback is None else [callback] if callable(callback) else list(callback)
        dt = float(np.real(dt))
        for i in range(int(n_steps)):
            if grid.update_pot:
                grid.update_potential(grid.t + dt / 2)
            grid._psi = self._step(grid, np.asarray(grid.psi), dt)
            grid.t = grid.t + dt
            if callbacks and (i + 1) % every == 0:
                for cb in callbacks:
                    cb(grid)

    def _apply_h(self, grid, psi, V=None):
        """$H\\psi$ with the kinetic energy applied by FFT; ``V`` replaces the
        grid's potential if given."""
        self.n_hamiltonian += 1
        kinetic = scipy.fft.ifftn(grid.k_squared / 2 * scipy.fft.fftn(psi))
        return kinetic + (grid.V if V is None else V) * psi


class CrankNicolson(_Propagator):
    """Crank-Nicolson with the periodic three-point Laplacian, on 1d grids."""

    def __init__(self):
        super().__init__()
        self._cache = (None, None, None)

    def _step(self, grid, psi, dt):
        if grid.dim != 1:
            raise ValueError("CrankNicolson is implemented for 1d grids")
        key = (id(grid.V), dt, grid.grid_samples)
        if self._cache[0] != key:
            n = grid.grid_samples
            off = -0.5 / grid.dx**2 * np.ones(n)
            diag = 1.0 / grid.dx**2 + np.asarray(grid.V)
            h = scipy.sparse.diags([off[:-1], diag, off[:-1]], [-1, 0, 1], format="lil", dtype=complex)
            h[0, n - 1] = h[n - 1, 0] = off[0]  # periodic, like the FFT grids
            h = h.tocsc()
            one = scipy.sparse.identity(n, dtype=complex, format="csc")
            self._cache = (key, scipy.sparse.linalg.splu(one + 0.5j * dt * h), one - 0.5j * dt * h)
        _, lhs, rhs = self._cache
        self.n_hamiltonian += 1
        return lhs.solve(rhs @ psi)


class Chebyshev(_Propagator):
    r"""Chebyshev expansion of $e^{-iH\Delta t}$.

    The spectrum of $H$ on the grid lies in $[E_\min, E_\max]$ with
    $E_\min = \min V$ and $E_\max = \max V + \max k^2/2$; with the half
    width $R = (E_\max - E_\min)/2$, the expansion needs about
    $R\Delta t$ terms plus a few, and the series is cut where the Bessel
    coefficients $J_n(R\Delta t)$ fall below ``tol``.

    Parameters
    ----------
    tol : float, optional
        Accuracy of the expansion.
    """

    def __init__(self, tol=1e-14):
        super().__init__()
        self.tol = float(tol)
        self.n_terms = 0

    def _step(self, grid, psi, dt):
        v = np.real(np.asarray(grid.V))
        e_min, e_max = v.min(), v.max() + np.max(grid.k_squared) / 2
        center, radius = (e_max + e_min) / 2, (e_max - e_min) / 2 * 1.01
        alpha = radius * dt
        n_max = int(alpha + 20 * alpha ** (1 / 3) + 40)
        orders = np.arange(n_max)
        coeffs = jv(orders, alpha)
        coeffs[1:] *= 2
        keep = np.nonzero(np.abs(coeffs) > self.tol)[0]
        n_terms = keep[-1] + 1 if len(keep) else 1
        self.n_terms = int(n_terms)
        # with an absorber -i eta the polynomials grow like (d + sqrt(1 + d^2))^n, d = eta / radius
        d = np.max(np.abs(np.imag(np.asarray(grid.V)))) / radius
        if n_terms * np.log10(d + np.sqrt(1 + d**2)) > 10:  # 10 of the 16 digits lost
            raise ValueError("the absorber is too strong for the Chebyshev expansion: use SplitOperator")

        def h_scaled(phi):
            return (self._apply_h(grid, phi) - center * phi) / radius

        phi_prev, phi = psi, -1j * h_scaled(psi)
        result = coeffs[0] * phi_prev + coeffs[1] * phi
        for n in range(2, n_terms):
            # T_n recursion for -i H: phi_n = -2i H phi_{n-1} + phi_{n-2}, with the factor (-i)^n kept in phi
            phi_prev, phi = phi, -2j * h_scaled(phi) + phi_prev
            result = result + coeffs[n] * phi
        return np.exp(-1j * center * dt) * result


class Lanczos(_Propagator):
    r"""Short iterative Lanczos propagation.

    Each step builds an orthonormal Krylov basis $\psi, H\psi, \dots$ of at
    most ``max_dim`` vectors, stops when the estimated error of
    $e^{-iH\Delta t}\psi$ in the Krylov space falls below ``tol``, and
    exponentiates the small tridiagonal matrix exactly.

    Parameters
    ----------
    tol : float, optional
        Accuracy per step.
    max_dim : int, optional
        Largest Krylov dimension; a step that needs more raises an error
        (use a smaller time step).
    """

    def __init__(self, tol=1e-12, max_dim=60):
        super().__init__()
        self.tol = float(tol)
        self.max_dim = int(max_dim)
        self.dimensions = []

    def _step(self, grid, psi, dt, V=None):
        _check_hermitian(grid.V if V is None else V)
        norm = np.sqrt(np.vdot(psi, psi).real)
        basis = [psi / norm]
        alphas, betas = [], []
        previous, beta = 0.0, 0.0
        for m in range(1, self.max_dim + 1):
            w = self._apply_h(grid, basis[-1], V) - beta * previous
            alpha = np.vdot(basis[-1], w).real
            w = w - alpha * basis[-1]
            for b in basis:  # full reorthogonalization keeps the basis orthonormal
                w = w - np.vdot(b, w) * b
            alphas.append(alpha)
            beta_next = np.sqrt(np.vdot(w, w).real)
            if m > 1:
                energies, vectors = eigh_tridiagonal(np.array(alphas), np.array(betas))
            else:
                energies, vectors = np.array(alphas), np.ones((1, 1))
            coefficients = vectors @ (np.exp(-1j * energies * dt) * vectors[0].conj())
            # the error estimate: the weight that would leak into the next Krylov vector
            if beta_next * abs(coefficients[-1]) < self.tol or beta_next < 1e-14:
                break
            if m == self.max_dim:
                raise RuntimeError("Lanczos did not converge: use a smaller time step or a larger max_dim")
            betas.append(beta_next)
            previous, beta = basis[-1], beta_next
            basis.append(w / beta_next)
        self.dimensions.append(m)
        return norm * sum(c * b for c, b in zip(coefficients, basis, strict=True))


class Magnus4(_Propagator):
    r"""Fourth order commutator-free Magnus integrator.

    For $H(t) = T + V(t)$, one step is

    $$\psi(t + \Delta t) = e^{-i\Delta t(\alpha_1 H_1 + \alpha_2 H_2)}\,
    e^{-i\Delta t(\alpha_2 H_1 + \alpha_1 H_2)}\,\psi(t),$$

    with $H_{1,2} = H(t + (\frac12 \mp \frac{\sqrt3}{6})\Delta t)$ at the
    Gauss points and $\alpha_{1,2} = \frac14 \mp \frac{\sqrt3}{6}$.
    Each exponential holds a fixed Hamiltonian
    $\frac12 T + \alpha V_1 + \alpha' V_2$ and is applied by short
    iterative Lanczos. The global error is $O(\Delta t^4)$, against
    $O(\Delta t^2)$ for the exponential midpoint rule of the other
    propagators here and for the Strang splitting; no commutators of $H$
    are needed. For a static potential, it is exact like :class:`Lanczos`.

    Parameters
    ----------
    tol, max_dim
        Passed on to the Lanczos exponentials, see :class:`Lanczos`.
    """

    c1, c2 = 0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6
    alpha1, alpha2 = 0.25 - np.sqrt(3) / 6, 0.25 + np.sqrt(3) / 6

    def __init__(self, tol=1e-12, max_dim=60):
        super().__init__()
        self._lanczos = Lanczos(tol, max_dim)

    @property
    def n_hamiltonian(self):
        """Applications of $H$ so far."""
        return self._lanczos.n_hamiltonian

    @n_hamiltonian.setter
    def n_hamiltonian(self, value):
        if hasattr(self, "_lanczos"):
            self._lanczos.n_hamiltonian = value

    def propagate(self, grid, dt, n_steps, callback=None, every=1):
        """Do ``n_steps`` steps of length ``dt``; ``callback(grid)`` after
        every ``every`` steps."""
        _check(grid, dt)
        callbacks = [] if callback is None else [callback] if callable(callback) else list(callback)
        dt = float(np.real(dt))
        for i in range(int(n_steps)):
            if grid.update_pot:
                grid.update_potential(grid.t + self.c1 * dt)
                v1 = np.array(grid.V)
                grid.update_potential(grid.t + self.c2 * dt)
                v2 = np.array(grid.V)
            else:
                v1 = v2 = np.asarray(grid.V)
            # exp(-i dt (a2 H1 + a1 H2)) first; a1 + a2 = 1/2, so each holds T/2
            psi = np.asarray(grid.psi)
            psi = self._lanczos._step(grid, psi, dt / 2, 2 * (self.alpha2 * v1 + self.alpha1 * v2))
            psi = self._lanczos._step(grid, psi, dt / 2, 2 * (self.alpha1 * v1 + self.alpha2 * v2))
            grid._psi = psi
            grid.t = grid.t + dt
            if callbacks and (i + 1) % every == 0:
                for cb in callbacks:
                    cb(grid)
