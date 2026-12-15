r"""The time-dependent Hartree (TDH) approximation for two degrees of freedom.

The wavefunction of a 2d grid is approximated by a single product

$$\Psi(x, y, t) \approx a(t)\,\varphi_x(x, t)\,\varphi_y(y, t),$$

and the Dirac-Frenkel variational principle gives one Schrödinger equation
for each factor, in the mean field of the other:

$$i\partial_t\varphi_x = \big(T_x + \bar V_x(x, t)\big)\varphi_x,\qquad
\bar V_x(x, t) = \int |\varphi_y(y, t)|^2\, V(x, y, t)\,\mathrm{d}y,$$

and likewise for $\varphi_y$, with $a(t) = \exp\big(i\int\langle V\rangle
\mathrm{d}t\big)$ removing the mean potential energy that the two factors
count twice. The cost is that of two 1d problems instead of one 2d problem,
and for $d$ degrees of freedom the gain is exponential; the price is that
the product cannot become entangled. TDH is exact for a separable
potential and conserves the norm and the energy $\langle\Psi|H|\Psi\rangle$.
Its multiconfiguration extension (MCTDH) uses sums of such products.
Cmp. Dirac, Proc. Camb. Phil. Soc. **26**, 376 (1930); Tannor,
*Introduction to Quantum Mechanics: A Time-Dependent Perspective*, sec. 9.6;
Meyer, Manthe and Cederbaum, Chem. Phys. Lett. **165**, 73 (1990).

>>> tdh = so.tdh.Hartree(grid)  # the best product approximation of grid.psi
>>> tdh.propagate(0.01, 1000)
>>> overlap = np.vdot(tdh.psi, exact) * grid.dV
"""

import numpy as np

__all__ = ["Hartree"]


class Hartree:
    r"""Time-dependent Hartree propagation of a product state on a
    :class:`~so_schroedinger.grid.Grid2d`.

    The grid supplies the coordinates and the potential $V(x, y, t)$; it is
    not changed. The factors are propagated with the symmetric split
    operator scheme, with the mean fields updated between the half steps;
    since a potential step leaves $|\varphi|^2$ and thus the mean fields
    unchanged, the scheme is second order like the Strang splitting.

    Parameters
    ----------
    grid : Grid2d
        Grid with the potential; its rotation and magnetic field are not
        used.
    phi_x, phi_y : array, optional
        Initial factors on ``grid.x_vals`` and ``grid.y_vals``. By default,
        the normalized product closest to ``grid.psi`` (its leading singular
        vectors), whose overlap with ``grid.psi`` is the largest singular
        value $s_0$.
    """

    def __init__(self, grid, phi_x=None, phi_y=None):
        if grid.dim != 2:
            raise ValueError("Hartree needs a Grid2d")
        self.grid = grid
        self.t = grid.t
        self.dx, self.dy = grid.dx, grid.dy
        self._half_kx = grid.kx_vals**2 / 2
        self._half_ky = grid.ky_vals**2 / 2
        if phi_x is None or phi_y is None:
            u, _, vh = np.linalg.svd(np.asarray(grid.psi) * np.sqrt(grid.dV))
            phi_x, phi_y = u[:, 0] / np.sqrt(self.dx), vh[0] / np.sqrt(self.dy)
        self.amplitude = 1.0 + 0.0j
        self.phi_x = np.array(phi_x, dtype=complex)
        self.phi_y = np.array(phi_y, dtype=complex)
        self.phi_x /= np.sqrt(np.sum(np.abs(self.phi_x) ** 2) * self.dx)
        self.phi_y /= np.sqrt(np.sum(np.abs(self.phi_y) ** 2) * self.dy)
        self._V = self._potential(self.t)

    def _potential(self, t):
        if self.grid.update_pot:
            self.grid.update_potential(t)
        return np.asarray(self.grid.V)

    def mean_fields(self, V=None):
        r"""$\bar V_x(x)$, $\bar V_y(y)$ and $\langle V\rangle$ for the
        current factors."""

        V = self._V if V is None else V
        rho_x = np.abs(self.phi_x) ** 2 * self.dx
        rho_y = np.abs(self.phi_y) ** 2 * self.dy
        v_x = V @ rho_y
        v_y = rho_x @ V
        return v_x, v_y, complex(rho_x @ v_x)

    def _kick(self, dt):
        v_x, v_y, v_mean = self.mean_fields()
        self.phi_x *= np.exp(-1j * v_x * dt)
        self.phi_y *= np.exp(-1j * v_y * dt)
        self.amplitude *= np.exp(1j * v_mean * dt)

    def step(self, dt):
        """One step of length ``dt`` (real)."""

        self._kick(dt / 2)
        self.phi_x = np.fft.ifft(np.exp(-1j * self._half_kx * dt) * np.fft.fft(self.phi_x))
        self.phi_y = np.fft.ifft(np.exp(-1j * self._half_ky * dt) * np.fft.fft(self.phi_y))
        self.t = self.t + dt
        if self.grid.update_pot:
            self._V = self._potential(self.t)
        self._kick(dt / 2)

    def propagate(self, dt, n_steps, callback=None, every=1):
        """Do ``n_steps`` steps of length ``dt``; ``callback(self)`` after
        every ``every`` steps."""

        callbacks = [] if callback is None else [callback] if callable(callback) else list(callback)
        for i in range(int(n_steps)):
            self.step(dt)
            if callbacks and (i + 1) % every == 0:
                for cb in callbacks:
                    cb(self)

    @property
    def psi(self):
        r"""The product $a\,\varphi_x(x)\varphi_y(y)$ on the grid."""
        return self.amplitude * np.outer(self.phi_x, self.phi_y)

    def energy(self):
        r"""$\langle\Psi|H|\Psi\rangle/\langle\Psi|\Psi\rangle$ of the product."""

        t_x = np.sum(self._half_kx * np.abs(np.fft.fft(self.phi_x)) ** 2) * self.dx / len(self.phi_x)
        t_y = np.sum(self._half_ky * np.abs(np.fft.fft(self.phi_y)) ** 2) * self.dy / len(self.phi_y)
        return float(t_x + t_y + np.real(self.mean_fields()[2]))
