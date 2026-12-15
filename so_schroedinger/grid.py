"""Grids hold the discretized wavefunction and potential."""

import logging

import numpy as np

# list of exported names:
__all__ = ["Grid", "Grid1d", "Grid2d", "Grid3d"]

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# Grids:
class Grid:
    """A grid object holds discrete representations of the wavepacket and the
    potential at a given time t. It also knows about the initial
    wavepacket."""

    def __init__(self, dim, potential, psi0, absorber=None, dtype=np.complex128, g=0.0):
        r"""Create a grid.

        Parameters
        ----------
        dim : int
            Spatial dimension.
        potential : Potential object
            The potential used in potential discretization.
        psi0 : WavePacket object
            Initial wavepacket object.
        absorber : Potential object, optional
            Absorbing boundary potential.
        dtype : {numpy.complex128, numpy.complex64}, optional
            Precision of the wavefunction and the potential.
        g : float, optional
            Strength of the nonlinear term $g|\psi|^2$ of the Gross-Pitaevskii
            equation.
        """

        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.complex64, np.complex128):
            raise ValueError("dtype must be complex64 or complex128")
        self.dim = dim
        self._potential = potential
        self._absorber = absorber
        self._psi0 = psi0
        self.t = 0.0
        self.update_pot = potential.is_time_dependent
        self.g = float(g)
        self.mean_field = []  # further terms of the energy functional, e.g. dipolar interactions
        self.lz_coefficient = 0.0  # H contains -lz_coefficient * L_z (2d rotation or magnetic field)
        self._extra_potential = 0.0  # e.g. the diamagnetic term of a magnetic field
        self.xp = np  # array module of psi and V: numpy, or e.g. cupy after to_device()

    @property
    def psi(self):
        r"""Current wavefunction $\psi(t)$.

        Assigning to it stores a copy, so the propagation never changes the
        array that was assigned. Reading it gives the grid's own array, which
        the next step may change in place: use ``grid.psi.copy()`` to keep a
        snapshot.
        """
        return self._psi

    @psi.setter
    def psi(self, value):
        psi = self.xp.asarray(value, dtype=self.dtype)
        self._psi = psi.copy() if psi is value else psi

    @property
    def V(self):
        """Current potential $V(t)$, including the absorber."""
        return self._pot

    @property
    def psi_norm(self):
        r"""Norm $\Vert\psi\Vert$."""
        return float(self.xp.sqrt(self.xp.sum(self.xp.abs(self._psi) ** 2) * self.dV))

    @property
    def density(self):
        r"""Probability density $\vert\psi\vert^2$."""
        return self.xp.abs(self._psi) ** 2

    def to_device(self, xp):
        r"""Move $\psi$, $V$ and the kinetic energy to another array module,
        e.g. ``import cupy; grid.to_device(cupy)`` to propagate on a GPU.

        ``SplitOperator`` then works with the arrays of that module (its
        ``exp`` and ``fft``), and ``grid.psi``, ``grid.V``, ``grid.density``
        and ``grid.psi_norm`` stay on the device. Time-dependent potentials
        are evaluated with NumPy and copied over at each step, which is slow.
        Most analyzers, plots and eigenstate solvers need NumPy arrays: call
        :meth:`to_host` first. Use ``dtype=numpy.complex64`` for the best
        speed on GPUs.

        Parameters
        ----------
        xp : module
            A NumPy-compatible array module with ``asarray``, ``exp``,
            ``abs``, ``sum``, ``sqrt`` and ``fft``.
        """

        self.xp = xp
        self._psi = xp.asarray(self._psi)
        self._pot = xp.asarray(self._pot)
        self.k_squared = xp.asarray(self.k_squared)
        if not np.isscalar(self._absorber0):
            self._absorber0 = xp.asarray(self._absorber0)
        if not np.isscalar(self._extra_potential):
            self._extra_potential = xp.asarray(self._extra_potential)
        return self

    def to_host(self):
        """Move all arrays back to NumPy (undoes :meth:`to_device`)."""

        def host(a):
            if hasattr(a, "get"):  # cupy
                return a.get()
            return np.asarray(a)

        self.xp = np
        self._psi = host(self._psi)
        self._pot = host(self._pot)
        self.k_squared = host(self.k_squared)
        if not np.isscalar(self._absorber0):
            self._absorber0 = host(self._absorber0)
        if not np.isscalar(self._extra_potential):
            self._extra_potential = host(self._extra_potential)
        return self

    def expectation_kinetic(self):
        r"""Kinetic energy $\langle T\rangle = \langle k^2/2\rangle$, computed in
        momentum space."""
        rho_k = np.abs(np.fft.fftn(self._psi)) ** 2
        return np.sum(self.k_squared / 2.0 * rho_k) / np.sum(rho_k)

    def expectation_potential(self):
        r"""Potential energy $\langle V\rangle$; absorbers (the imaginary part of
        $V$) do not contribute."""
        rho = self.density
        return np.sum(np.real(self._pot) * rho) / np.sum(rho)

    @property
    def is_nonlinear(self):
        """Whether the grid has a mean field, $g \ne 0$ or terms in ``mean_field``."""
        return self.g != 0.0 or bool(self.mean_field)

    def mean_field_potential(self, rho):
        r"""The mean-field potential $g\rho + \sum_i U_i[\rho]$ for the density
        ``rho`` (normalized to 1)."""
        potential = self.g * rho
        for term in self.mean_field:
            potential = potential + term.potential(self, rho)
        return potential

    def expectation_interaction(self):
        r"""Mean field interaction energy $\frac{g}{2}\int|\psi|^4\,\mathrm{d}V$
        of the Gross-Pitaevskii equation, plus the energies of the
        ``mean_field`` terms, for $\psi$ normalized to 1; zero for a linear
        grid."""
        if not self.is_nonlinear:
            return 0.0
        rho = self.density
        rho = rho / (np.sum(rho) * self.dV)
        energy = 0.5 * self.g * np.sum(rho**2) * self.dV
        for term in self.mean_field:
            energy += term.energy(self, rho)
        return float(energy)

    def energy(self):
        r"""Energy $\langle H\rangle = \langle T\rangle + \langle V\rangle$, plus
        the interaction energy for $g \ne 0$ (the Gross-Pitaevskii energy
        functional), and $-(\Omega + B/2)\langle L_z\rangle$ on a rotating 2d grid
        or in a magnetic field (the energy in the rotating frame)."""
        energy = self.expectation_kinetic() + self.expectation_potential() + self.expectation_interaction()
        if self.lz_coefficient:
            energy -= self.lz_coefficient * self.expectation_lz()
        return energy

    def chemical_potential(self):
        r"""Chemical potential $\mu = \langle T\rangle + \langle V\rangle +
        \int U[\rho]\,\rho\,\mathrm{d}V$, with the mean-field potential $U$
        ($g\rho$ for the Gross-Pitaevskii equation): the eigenvalue of a
        stationary state; equal to the energy for a linear grid."""
        if not self.mean_field:  # quadratic interactions only: mu = E + E_int
            return self.energy() + self.expectation_interaction()
        rho = self.density
        rho = rho / (np.sum(rho) * self.dV)
        interaction = float(np.sum(self.mean_field_potential(rho) * rho) * self.dV)
        return self.energy() - self.expectation_interaction() + interaction

    def update_potential(self, t):
        """Update potential for time $t$."""

        V = self.xp.asarray(np.asarray(self._potential.V(self._r, t), dtype=complex)) + self._extra_potential
        self._pot = (V + self._absorber0).astype(self.dtype)
        self._pot_t = t

    def renormalize_psi(self):
        r"""Renormalize $\psi$ such that $\Vert\psi\Vert = 1$."""

        self._psi = self._psi / self.psi_norm

    def _initialize(self):
        """Sample absorber, potential and initial wavefunction on the grid
        positions ``self._r``; called by derived classes once the grid is set
        up."""

        if self._absorber is not None:
            self._absorber0 = np.asarray(self._absorber.V(self._r, 0.0), dtype=complex)
        else:
            self._absorber0 = 0.0
        self.update_potential(0.0)
        self.psi = self._psi0.psi(self._r)

        log.info("Maximum potential (real) value on grid V_max = %s", np.max(np.real(self._pot)))
        log.info("Minimum potential (real) value on grid V_min = %s", np.min(np.real(self._pot)))
        log.info("Maximum kinetic energy supported by grid T_max = %s", np.max(self.k_squared / 2.0))

    def _geometry(self):
        """Lower grid bounds, extents and sample numbers, for checks on load."""

        if self.dim == 1:
            return {"lower": [self.x_vals[0]], "extent": [self.x_extent], "samples": [self.grid_samples]}
        if self.dim == 2:
            return {
                "lower": [self.x_vals[0], self.y_vals[0]],
                "extent": [self.x_extent, self.y_extent],
                "samples": list(self.grid_samples),
            }
        return {
            "lower": [self.x_vals[0], self.y_vals[0], self.z_vals[0]],
            "extent": [self.x_extent, self.y_extent, self.z_extent],
            "samples": list(self.grid_samples),
        }

    def save_state(self, file):
        r"""Save $\psi$ and $t$ with the grid geometry to a NumPy ``.npz`` file,
        e.g. as a checkpoint of a long run.

        The potential and the absorber are not saved: a run is resumed by
        creating the grid as before and calling :meth:`load_state`.

        Parameters
        ----------
        file : str, path or file object
            Where to save; ``.npz`` is appended to a file name without it.
        """

        geo = self._geometry()
        np.savez(file, psi=self._psi, t=np.asarray(self.t), dim=self.dim, **{k: np.asarray(v) for k, v in geo.items()})

    def load_state(self, file):
        r"""Load $\psi$ and $t$ saved with :meth:`save_state` into this grid.

        The grid must have the same dimension, bounds and number of points as
        the saved one; the potential is evaluated at the loaded time.

        Parameters
        ----------
        file : str, path or file object
            A file written by :meth:`save_state`.
        """

        with np.load(file) as data:
            _check_geometry(self, data)
            self.psi = data["psi"]
            self.t = data["t"].item()
        if self.update_pot:
            self.update_potential(self.t)

    def suggest_time_step(self, safety=3.0):
        r"""Suggest a time step from the potential landscape elevation. The
        highest difference in total energy that is possible is $\Delta E =
        \Delta V$, which corresponds to $\delta\omega = \Delta V$ (atomic
        units!) or $\delta t = 2\pi/\Delta V$.

        Do not use this for tiny or vanishing potentials as e.g. in
        free-particle propagation.

        Parameters
        ----------
        safety : float, optional
            Divide computed dt by this number for safer propagation.

        Returns
        -------
        dt : float
            Suggested time step.
        """

        return 2 * np.pi / (safety * (np.max(np.real(self.V)) - np.min(np.real(self.V))))


def _check_geometry(grid, data):
    """Raise ValueError if saved data does not fit the grid."""

    geo = grid._geometry()
    if int(data["dim"]) != grid.dim:
        raise ValueError(f"saved state is {int(data['dim'])}d, the grid is {grid.dim}d")
    if list(data["samples"]) != geo["samples"]:
        raise ValueError(f"saved state has {list(data['samples'])} points, the grid has {geo['samples']}")
    if not (np.allclose(data["lower"], geo["lower"]) and np.allclose(data["extent"], geo["extent"])):
        raise ValueError("saved state and grid have different bounds")


class Grid1d(Grid):
    r"""One dimensional periodic grid.

    The grid points are $x_j = x_\mathrm{min} + j\,\Delta x$ with $\Delta x =
    (x_\mathrm{max} - x_\mathrm{min})/N$, i.e. the right boundary is not
    included, as appropriate for the periodicity implied by the FFT.
    """

    def __init__(self, size, grid_samples, potential, psi0, absorber=None, dtype=np.complex128, g=0.0, mean_field=None):
        r"""Create a 1d grid.

        Parameters
        ----------
        size : tuple of float
            Grid boundaries (x_min, x_max).
        grid_samples : int
            Number of grid points; powers of two are fastest.
        potential : Potential object
            The potential used in potential discretization.
        psi0 : WavePacket object
            Initial wavepacket object.
        absorber : Potential object, optional
            Absorbing boundary potential.
        dtype : {numpy.complex128, numpy.complex64}, optional
            Precision of the wavefunction and the potential; complex64
            halves memory and is faster for large grids, at a relative
            accuracy of about 1e-6.
        g : float, optional
            Nonlinearity of the Gross-Pitaevskii equation, $i\partial_t\psi =
            (T + V + g|\psi|^2)\psi$, for a condensate with $\psi$ normalized
            to 1 (so $g$ includes the number of atoms); 0 for the linear
            Schroedinger equation.
        mean_field : list, optional
            Further terms of the condensate's energy functional, such as
            :class:`~so_schroedinger.dipolar.DipolarInteraction` and
            :class:`~so_schroedinger.dipolar.QuantumFluctuations`.
        """

        super().__init__(1, potential, psi0, absorber, dtype, g)
        self.mean_field = list(mean_field or [])
        if np.ndim(grid_samples) > 0:
            grid_samples = grid_samples[0]
        self.grid_samples = int(grid_samples)
        self.x_extent = float(size[1]) - float(size[0])
        self.x_vals = np.linspace(size[0], size[1], self.grid_samples, endpoint=False)
        self.dx = self.x_extent / self.grid_samples
        self.k_vals = 2 * np.pi * np.fft.fftfreq(self.grid_samples, self.dx)

        self.dV = self.dx
        self.k_squared = self.k_vals**2
        self._r = self.x_vals
        self._initialize()

    def make_psi_periodic(self):
        """Try to avoid Gibbs' phenomenon by manually making the wavefunction
        periodic.
        """

        psi_val = (self._psi[0] + self._psi[-1]) / 2.0
        self._psi[0] = psi_val
        self._psi[-1] = psi_val

    def expectation_x(self):
        r"""Position expectation value $\langle x\rangle$."""
        return np.sum(self.x_vals * self.density) / np.sum(self.density)

    def expectation_p(self):
        r"""Momentum expectation value $\langle p\rangle$, computed in momentum
        space."""
        Psi = np.fft.fft(self._psi)
        return np.sum(self.k_vals * np.abs(Psi) ** 2) / np.sum(np.abs(Psi) ** 2)

    def width_x(self):
        r"""Position uncertainty $\Delta x$."""
        x_mean = self.expectation_x()
        return np.sqrt(np.sum((self.x_vals - x_mean) ** 2 * self.density) / np.sum(self.density))


class Grid2d(Grid):
    r"""Two dimensional periodic grid.

    Arrays are indexed as ``psi[i, j]`` with $x_i$ along the first and $y_j$
    along the second axis (``indexing="ij"``). As in 1d, the upper
    boundaries are not included. 2d potentials and wavepackets are evaluated
    with ``r = (X, Y)``, a tuple of coordinate arrays.
    """

    def __init__(
        self,
        size,
        grid_samples,
        potential,
        psi0,
        absorber=None,
        dtype=np.complex128,
        g=0.0,
        rotation=0.0,
        magnetic_field=0.0,
        mean_field=None,
    ):
        r"""Create a 2d grid.

        Parameters
        ----------
        size : tuple
            Grid boundaries ((x_min, x_max), (y_min, y_max)).
        grid_samples : int or tuple of int
            Number of grid points (N_x, N_y); powers of two are fastest.
        potential : Potential object
            The potential used in potential discretization.
        psi0 : WavePacket object
            Initial wavepacket object.
        absorber : Potential object, optional
            Absorbing boundary potential.
        dtype : {numpy.complex128, numpy.complex64}, optional
            Precision of the wavefunction and the potential; complex64
            halves memory and is faster for large grids, at a relative
            accuracy of about 1e-6.
        g : float, optional
            Nonlinearity of the Gross-Pitaevskii equation, $i\partial_t\psi =
            (T + V + g|\psi|^2)\psi$, for a condensate with $\psi$ normalized
            to 1 (so $g$ includes the number of atoms); 0 for the linear
            Schroedinger equation.
        rotation : float or callable, optional
            Angular velocity $\Omega$ of a frame rotating about the origin:
            adds $-\Omega L_z$ to the Hamiltonian, e.g. for a stirred
            condensate. A callable ``rotation(t)`` gives a time-dependent
            $\Omega(t)$, e.g. a ramp that spins up a condensate.
        magnetic_field : float or callable, optional
            Uniform magnetic field $B$ along $z$ for a particle of charge 1,
            in the symmetric gauge $\mathbf{A} = \frac{B}{2}(-y, x)$ about the
            origin: $H = \frac12(\mathbf{p} - \mathbf{A})^2 + V = T + V +
            \frac{B^2}{8}r^2 - \frac{B}{2}L_z$. The diamagnetic term
            $B^2 r^2/8$ is included in ``grid.V``. For an electron
            (charge $-1$), use $-B$. Rotation and field use an alternating
            splitting of the kinetic step, with exact steps for
            $p_x^2/2 + w\,y\,p_x$ and $p_y^2/2 - w\,x\,p_y$, where
            $w = \Omega + B/2$; the wave should vanish at the grid edges.
            A callable ``magnetic_field(t)`` gives a time-dependent field
            $B(t)$; its induced electric field
            $\mathbf{E} = -\partial_t\mathbf{A} = \frac{\dot B}{2}(y, -x)$
            (Faraday's law) is contained in the time-dependent Hamiltonian.

            With a callable rotation or field, the current values are
            ``grid.rotation`` and ``grid.magnetic_field``. Each kinetic step
            uses the value at its start, which is first order accurate in the
            rate of change: use time steps over which $\Omega$ and $B$ change
            little.
        mean_field : list, optional
            Further terms of the condensate's energy functional, such as
            :class:`~so_schroedinger.dipolar.DipolarInteraction` and
            :class:`~so_schroedinger.dipolar.QuantumFluctuations`.
        """

        super().__init__(2, potential, psi0, absorber, dtype, g)
        self.mean_field = list(mean_field or [])
        self._rotation_fn = rotation if callable(rotation) else None
        self._field_fn = magnetic_field if callable(magnetic_field) else None
        if self._rotation_fn or self._field_fn:
            self.update_pot = True
            rotation = self._rotation_fn(0.0) if self._rotation_fn else rotation
            magnetic_field = self._field_fn(0.0) if self._field_fn else magnetic_field
        self.rotation, self.magnetic_field = float(rotation), float(magnetic_field)
        self.lz_coefficient = self.rotation + self.magnetic_field / 2
        if np.ndim(grid_samples) == 0:
            grid_samples = (grid_samples, grid_samples)
        self.grid_samples = (int(grid_samples[0]), int(grid_samples[1]))
        (x0, x1), (y0, y1) = size
        self.x_extent, self.y_extent = float(x1) - float(x0), float(y1) - float(y0)
        self.x_vals = np.linspace(x0, x1, self.grid_samples[0], endpoint=False)
        self.y_vals = np.linspace(y0, y1, self.grid_samples[1], endpoint=False)
        self.dx = self.x_extent / self.grid_samples[0]
        self.dy = self.y_extent / self.grid_samples[1]
        self.dV = self.dx * self.dy
        self.X, self.Y = np.meshgrid(self.x_vals, self.y_vals, indexing="ij")
        self.kx_vals = 2 * np.pi * np.fft.fftfreq(self.grid_samples[0], self.dx)
        self.ky_vals = 2 * np.pi * np.fft.fftfreq(self.grid_samples[1], self.dy)
        self.k_squared = self.kx_vals[:, None] ** 2 + self.ky_vals[None, :] ** 2
        self._r = (self.X, self.Y)
        self._r_squared = self.X**2 + self.Y**2
        if self.magnetic_field or self._field_fn:
            self._extra_potential = self.magnetic_field**2 / 8 * self._r_squared
        self._initialize()

    def update_potential(self, t):
        """Update potential, and a time-dependent rotation or field, for time $t$."""

        if self._rotation_fn is not None:
            self.rotation = float(self._rotation_fn(t))
        if self._field_fn is not None:
            self.magnetic_field = float(self._field_fn(t))
            self._extra_potential = self.magnetic_field**2 / 8 * self._r_squared
        self.lz_coefficient = self.rotation + self.magnetic_field / 2
        super().update_potential(t)

    @property
    def time_dependent_lz(self):
        """True if the rotation or the magnetic field depends on time."""
        return self._rotation_fn is not None or self._field_fn is not None

    def set_lz_time(self, t):
        r"""Set the $L_z$ coefficient $\Omega(t) + B(t)/2$ for a kinetic step
        centred at time $t$; :meth:`update_potential` resets it."""

        rotation = self._rotation_fn(t) if self._rotation_fn is not None else self.rotation
        field = self._field_fn(t) if self._field_fn is not None else self.magnetic_field
        self.lz_coefficient = float(rotation) + float(field) / 2

    @property
    def extent(self):
        """(x_min, x_max, y_min, y_max), e.g. for ``imshow``."""
        return (self.x_vals[0], self.x_vals[0] + self.x_extent, self.y_vals[0], self.y_vals[0] + self.y_extent)

    def expectation_r(self):
        r"""Position expectation value $(\langle x\rangle, \langle y\rangle)$."""
        rho = self.density
        return np.sum(self.X * rho) / np.sum(rho), np.sum(self.Y * rho) / np.sum(rho)

    def width_r(self):
        r"""Position uncertainties $(\Delta x, \Delta y)$."""
        rho = self.density / np.sum(self.density)
        x_mean, y_mean = np.sum(self.X * rho), np.sum(self.Y * rho)
        return np.sqrt(np.sum((self.X - x_mean) ** 2 * rho)), np.sqrt(np.sum((self.Y - y_mean) ** 2 * rho))

    def apply_lz(self, psi=None):
        r"""$L_z\psi = -i(x\partial_y - y\partial_x)\psi$ with spectral derivatives."""
        psi = self._psi if psi is None else psi
        d_x = np.fft.ifft(1j * self.kx_vals[:, None] * np.fft.fft(psi, axis=-2), axis=-2)
        d_y = np.fft.ifft(1j * self.ky_vals[None, :] * np.fft.fft(psi, axis=-1), axis=-1)
        return -1j * (self.X * d_y - self.Y * d_x)

    def expectation_lz(self):
        r"""Canonical angular momentum $\langle L_z\rangle$ about the origin."""
        return np.real(np.sum(np.conj(self._psi) * self.apply_lz())) / np.sum(np.abs(self._psi) ** 2)

    def expectation_p(self):
        r"""Momentum expectation value $(\langle p_x\rangle, \langle p_y\rangle)$."""
        rho_k = np.abs(np.fft.fft2(self._psi)) ** 2
        norm = np.sum(rho_k)
        return np.sum(self.kx_vals[:, None] * rho_k) / norm, np.sum(self.ky_vals[None, :] * rho_k) / norm


class Grid3d(Grid):
    r"""Three dimensional periodic grid.

    Arrays are indexed as ``psi[i, j, l]`` with $x_i$, $y_j$, $z_l$ along the
    three axes (``indexing="ij"``); potentials and wavepackets are evaluated
    with ``r = (X, Y, Z)``. A grid of $N^3$ points needs $16N^3$ bytes per
    complex128 array (268 MB at $N = 256$), so ``dtype=numpy.complex64`` and
    :meth:`~Grid.to_device` help for large grids.
    """

    def __init__(self, size, grid_samples, potential, psi0, absorber=None, dtype=np.complex128, g=0.0, mean_field=None):
        r"""Create a 3d grid.

        Parameters
        ----------
        size : tuple
            Grid boundaries ((x_min, x_max), (y_min, y_max), (z_min, z_max)).
        grid_samples : int or tuple of int
            Number of grid points (N_x, N_y, N_z); powers of two are fastest.
        potential : Potential object
            Evaluated as ``potential.V((X, Y, Z), t)``.
        psi0 : WavePacket object
            Evaluated as ``psi0.psi((X, Y, Z))``.
        absorber : Potential object, optional
            Absorbing boundary potential.
        dtype : {numpy.complex128, numpy.complex64}, optional
            Precision of the wavefunction and the potential.
        g : float, optional
            Nonlinearity of the Gross-Pitaevskii equation.
        mean_field : list, optional
            Further terms of the condensate's energy functional, such as
            :class:`~so_schroedinger.dipolar.DipolarInteraction` and
            :class:`~so_schroedinger.dipolar.QuantumFluctuations`.
        """

        super().__init__(3, potential, psi0, absorber, dtype, g)
        self.mean_field = list(mean_field or [])
        if np.ndim(grid_samples) == 0:
            grid_samples = (grid_samples,) * 3
        self.grid_samples = tuple(int(n) for n in grid_samples)
        (x0, x1), (y0, y1), (z0, z1) = size
        self.x_extent, self.y_extent = float(x1) - float(x0), float(y1) - float(y0)
        self.z_extent = float(z1) - float(z0)
        nx, ny, nz = self.grid_samples
        self.x_vals = np.linspace(x0, x1, nx, endpoint=False)
        self.y_vals = np.linspace(y0, y1, ny, endpoint=False)
        self.z_vals = np.linspace(z0, z1, nz, endpoint=False)
        self.dx, self.dy, self.dz = self.x_extent / nx, self.y_extent / ny, self.z_extent / nz
        self.dV = self.dx * self.dy * self.dz
        self.X, self.Y, self.Z = np.meshgrid(self.x_vals, self.y_vals, self.z_vals, indexing="ij", sparse=False)
        self.kx_vals = 2 * np.pi * np.fft.fftfreq(nx, self.dx)
        self.ky_vals = 2 * np.pi * np.fft.fftfreq(ny, self.dy)
        self.kz_vals = 2 * np.pi * np.fft.fftfreq(nz, self.dz)
        self.k_squared = (
            self.kx_vals[:, None, None] ** 2 + self.ky_vals[None, :, None] ** 2 + self.kz_vals[None, None, :] ** 2
        )
        self._r = (self.X, self.Y, self.Z)
        self._initialize()

    def expectation_r(self):
        r"""Position expectation value $(\langle x\rangle, \langle y\rangle, \langle z\rangle)$."""
        rho = self.density
        norm = np.sum(rho)
        return tuple(float(np.sum(c * rho) / norm) for c in (self.X, self.Y, self.Z))

    def width_r(self):
        r"""Position uncertainties $(\Delta x, \Delta y, \Delta z)$."""
        rho = self.density / np.sum(self.density)
        widths = []
        for c in (self.X, self.Y, self.Z):
            mean = np.sum(c * rho)
            widths.append(float(np.sqrt(np.sum((c - mean) ** 2 * rho))))
        return tuple(widths)

    def expectation_p(self):
        r"""Momentum expectation value $(\langle p_x\rangle, \langle p_y\rangle, \langle p_z\rangle)$."""
        rho_k = np.abs(np.fft.fftn(self._psi)) ** 2
        norm = np.sum(rho_k)
        return (
            float(np.sum(self.kx_vals[:, None, None] * rho_k) / norm),
            float(np.sum(self.ky_vals[None, :, None] * rho_k) / norm),
            float(np.sum(self.kz_vals[None, None, :] * rho_k) / norm),
        )
