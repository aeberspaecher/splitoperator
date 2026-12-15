r"""Optimal control: shape a field so that a state reaches a target.

The Hamiltonian is $H(t) = T + V + \sum_c \varepsilon_c(t)\,\mu_c(\mathbf r)$, with
the controls $\varepsilon_c$ piecewise constant on the steps of a split
operator propagation, e.g. a laser field with the coupling $\mu = x$ or a
tilt of a double well. The figure of merit is the fidelity

$$F = |\langle\psi_\mathrm{target}|\psi(T)\rangle|^2 .$$

:class:`ControlProblem` gives $F$ and its *exact* gradient with respect to all
$\varepsilon_{c,j}$ for the discretized propagator, from one forward and one
backward propagation (GRAPE: Khaneja et al., J. Magn. Reson. **172**, 296
(2005)). For the step $U_j = K\,e^{-i(V + \varepsilon_j\mu)\Delta t}K$ with
$K = e^{-iT\Delta t/2}$,

$$\frac{\partial\tau}{\partial\varepsilon_j} = -i\Delta t\,\langle\xi_j|\mu|\phi_j\rangle,
\qquad \tau = \langle\psi_\mathrm{target}|\psi(T)\rangle,$$

where $\phi_j$ is the forward state just after the potential step $j$ and
$\xi_j$ the target propagated backward to the same point. The step is the
symmetric splitting with the kinetic half steps outside, so that each step
has one field value; :class:`~so_schroedinger.timeprop.SplitOperator` puts
the potential outside, and the two agree to second order in $\Delta t$.
:func:`grape` hands this to a quasi-Newton optimizer (L-BFGS).
"""

import numpy as np
from scipy.optimize import minimize

__all__ = ["ControlProblem", "grape"]


class ControlProblem:
    """A state-to-state control problem on a (single-component) grid.

    Parameters
    ----------
    grid : Grid1d, Grid2d or Grid3d
        Grid with the field-free potential $V$ (time-independent, linear:
        $g = 0$).
    couplings : array or list of arrays
        The coupling operators $\\mu_c(\\mathbf r)$ on the grid, e.g. ``grid.x_vals``
        for a dipole coupling.
    psi0, target : array
        Initial and target state on the grid (normalized here).
    duration : float
        Total time $T$.
    n_steps : int
        Number of time steps; the controls are constant on each.
    """

    def __init__(self, grid, couplings, psi0, target, duration, n_steps):
        if grid.update_pot or grid.is_nonlinear or getattr(grid, "n_components", 1) > 1:
            raise ValueError("ControlProblem needs a linear, single-component grid with a static potential")
        if getattr(grid, "lz_coefficient", 0.0):
            raise ValueError("rotation and magnetic fields are not supported")
        if isinstance(couplings, np.ndarray) and couplings.shape == np.shape(grid.psi):
            couplings = [couplings]
        self.grid = grid
        self.couplings = [np.asarray(np.broadcast_to(c, np.shape(grid.psi)), dtype=float) for c in couplings]
        self.n_steps = int(n_steps)
        self.dt = float(duration) / self.n_steps
        self.times = (np.arange(self.n_steps) + 0.5) * self.dt
        self._V = np.asarray(grid.V)
        self._half_kinetic = np.exp(-0.5j * np.asarray(grid.k_squared) * self.dt / 2)
        self.psi0 = self._normalize(psi0)
        self.target = self._normalize(target)

    @property
    def shape(self):
        """Shape of the control array: (number of couplings, number of steps)."""
        return (len(self.couplings), self.n_steps)

    def _normalize(self, psi):
        psi = np.asarray(psi, dtype=complex)
        return psi / np.sqrt(np.sum(np.abs(psi) ** 2) * self.grid.dV)

    def _kinetic(self, psi, adjoint=False):
        factor = np.conj(self._half_kinetic) if adjoint else self._half_kinetic
        return np.fft.ifftn(factor * np.fft.fftn(psi))

    def _potential(self, fields, j):
        v = self._V
        for c, mu in enumerate(self.couplings):
            v = v + fields[c, j] * mu
        return np.exp(-1j * v * self.dt)

    def propagate(self, fields, psi=None, keep=False):
        """Propagate ``psi`` (default the initial state) with the controls
        ``fields``; with ``keep``, also return the states after each potential
        step."""
        fields = np.reshape(fields, self.shape)
        psi = self.psi0 if psi is None else np.asarray(psi, dtype=complex)
        kept = []
        for j in range(self.n_steps):
            psi = self._potential(fields, j) * self._kinetic(psi)
            if keep:
                kept.append(psi)
            psi = self._kinetic(psi)
        return (psi, kept) if keep else psi

    def overlap(self, fields):
        r"""$\tau = \langle\psi_\mathrm{target}|\psi(T)\rangle$."""
        return np.vdot(self.target, self.propagate(fields)) * self.grid.dV

    def fidelity(self, fields):
        """$F = |\\tau|^2$."""
        return float(abs(self.overlap(fields)) ** 2)

    def fidelity_and_gradient(self, fields):
        """$F$ and $\\partial F/\\partial\\varepsilon_{c,j}$, shape :attr:`shape`."""
        fields = np.reshape(fields, self.shape)
        psi, kept = self.propagate(fields, keep=True)
        tau = np.vdot(self.target, psi) * self.grid.dV
        gradient = np.zeros(self.shape)
        xi = self.target
        for j in range(self.n_steps - 1, -1, -1):
            xi = self._kinetic(xi, adjoint=True)  # back through the last half kinetic step of step j
            for c, mu in enumerate(self.couplings):
                dtau = -1j * self.dt * np.vdot(xi, mu * kept[j]) * self.grid.dV
                gradient[c, j] = 2 * np.real(np.conj(tau) * dtau)
            xi = self._kinetic(np.conj(self._potential(fields, j)) * xi, adjoint=True)
        return float(abs(tau) ** 2), gradient


def grape(problem, fields, iterations=200, fluence_weight=0.0, bounds=None, callback=None):
    r"""Maximize the fidelity with L-BFGS, starting from ``fields``.

    The cost is $1 - F + \lambda\sum_{c,j}\varepsilon_{c,j}^2\Delta t$, with
    $\lambda$ the ``fluence_weight``, which keeps the fields small.

    Parameters
    ----------
    problem : ControlProblem
    fields : array
        Initial guess, shape ``problem.shape`` (or one row for one coupling).
    iterations : int, optional
        Maximum number of L-BFGS iterations.
    fluence_weight : float, optional
        Weight $\lambda$ of the fluence penalty.
    bounds : tuple, optional
        ``(low, high)`` for all field values.
    callback : callable, optional
        ``callback(fields, fidelity)`` after each iteration.

    Returns
    -------
    fields : array
        Optimized controls, shape ``problem.shape``.
    history : list of float
        Fidelity after each iteration.
    """

    history = []
    shape = problem.shape

    def cost(flat):
        fidelity, gradient = problem.fidelity_and_gradient(flat)
        penalty = fluence_weight * problem.dt
        return 1 - fidelity + penalty * np.sum(flat**2), (-gradient.ravel() + 2 * penalty * flat)

    def step(flat):
        history.append(problem.fidelity(flat))
        if callback is not None:
            callback(flat.reshape(shape), history[-1])

    x0 = np.broadcast_to(np.asarray(fields, dtype=float), shape).ravel().copy()
    result = minimize(
        cost,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=None if bounds is None else [bounds] * x0.size,
        callback=step,
        options={"maxiter": int(iterations), "gtol": 1e-12, "ftol": 1e-14},
    )
    return result.x.reshape(shape), history
