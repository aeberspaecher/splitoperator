"""Simple quantum time propagation in 1d and 2d.

All physical quantities are in (Hartree) atomic units
(numerical values: hbar = e = m = k_B = 1; c=1/alpha), cmp. also
http://en.wikipedia.org/wiki/Atomic_units
"""

import logging

import numpy as np
import scipy.fft

# list of exported symbols:
__all__ = ["Propagator", "SplitOperator"]

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------
class Propagator:
    """Base class for wavepacket time-propagation."""

    def step(self, grid, dt):
        """To be implemented in subclasses."""

        raise NotImplementedError


class SplitOperator(Propagator):
    r"""Split operator time propagation.

    Uses the symmetrized (Strang) splitting
    $e^{-iH\Delta t} \approx e^{-iV\Delta t/2} e^{-iT\Delta t} e^{-iV\Delta t/2}$
    with a local error of $O(\Delta t^3)$. The kinetic part is applied in
    momentum space via FFT.

    For a time-dependent potential, the opening half step uses $V(t)$ and
    the closing one $V(t+\Delta t)$,
    $e^{-iV(t+\Delta t)\Delta t/2} e^{-iT\Delta t} e^{-iV(t)\Delta t/2}$,
    which keeps the scheme symmetric in time and second order accurate.

    In :meth:`propagate`, the closing potential half step of one step and the
    opening half step of the next one use the same potential and are merged
    into a single full step as long as no callback or renormalization comes
    in between. This gives the same result with one array multiplication less
    per step, and the potential is evaluated only once per step.

    With ``order=4`` or ``order=6``, one step is a symmetric composition of
    3 or 9 Strang steps $S(c_j\Delta t)$ (Yoshida's triple jump, applied once
    or twice), which makes the global error $O(\Delta t^4)$ or
    $O(\Delta t^6)$ for the cost of 3 or 9 FFT pairs per step. Some of the
    $c_j$ are negative, so the substeps briefly go back in time; this is
    harmless in real time but not in imaginary time, where a backward
    kinetic step amplifies high momenta, so higher orders need a real
    $\Delta t$. An absorber also amplifies in the backward substeps. Where it is
    so strong that a substep would amplify by more than $e^{0.3}$ (such as near
    the divergence of ``ManolopoulosAbsorber1d``), the amplification is
    limited to that factor, which only makes the absorber stronger there.

    A negative real $\Delta t$ propagates backward in time, and ``grid.t``
    decreases.

    A time step with negative imaginary part, $\Delta t = -i\tau$, performs
    imaginary time evolution, which relaxes to the ground state.

    On a grid with a nonlinearity $g$, the potential steps use
    $V + g|\psi|^2$ (the Gross-Pitaevskii equation). Since the potential step
    does not change $|\psi|$, this is exact within the step, and the
    splitting keeps its order. The nonlinear split step is only stable for
    $\Delta t \lesssim 2\pi/k_\mathrm{max}^2$, where $k_\mathrm{max}^2$ is the
    largest $k^2$ on the grid (``grid.k_squared.max()``); larger steps let
    high momenta grow and the energy blow up.

    With ``damping=gamma > 0``, every step uses the complex step
    $(1 - i\gamma)\Delta t$ for a real $\Delta t$, and the wavefunction is
    put back to its norm after each run of steps. This is the dissipative
    Gross-Pitaevskii equation $i\partial_t\psi = (1 - i\gamma)(H - \mu)\psi$
    with $\mu(t)$ chosen to keep the norm fixed (Choi, Morgan and Bigelow,
    Phys. Rev. A 57, 4057 (1998); Tsubota, Kasamatsu and Ueda, Phys. Rev. A
    65, 023603 (2002)): real-time dynamics that slowly relaxes towards a
    stationary state, a model of the thermal cloud that damps a stirred
    condensate. ``grid.t`` advances by the real $\Delta t$.
    """

    def __init__(self, renormalize_every=0, workers=-1, order=2, damping=0.0):
        r"""Create a split operator propagator.

        Parameters
        ----------
        renormalize_every : int, optional
            Renormalize the wavefunction after this many steps have been made.
            Use 0 if you do not want renormalization.
        order : {2, 4, 6}, optional
            Order of the splitting in the time step.
        workers : int, optional
            Number of threads for the FFTs, passed on to ``scipy.fft``; -1
            uses all CPU cores. Other FFT libraries can be plugged in with
            ``scipy.fft.set_backend()``, e.g. ``pyfftw.interfaces.scipy_fft``.
        damping : float, optional
            Dimensionless damping $\gamma \ge 0$ of the dissipative
            Gross-Pitaevskii equation (see the class description); typical
            values are 0.01 to 0.1. Needs ``order=2`` and a real time step.
        """

        if order not in (2, 4, 6):
            raise ValueError("order must be 2, 4 or 6")
        if damping < 0.0:
            raise ValueError("damping must not be negative")
        if damping and order != 2:
            raise ValueError("damping needs order=2")
        self.damping = float(damping)
        self.order = order
        self._coeffs = _triple_jump(order)
        self._stepcount = 0
        self._renormalize_every = int(renormalize_every)
        self.workers = workers
        self.ground_state_energy = None
        self._kin_cache = (None, {})  # (k_squared array, {dt: exp(-i k^2 dt/2)})
        self._pot_cache = (None, {})  # (V array, {(dt, limit_growth): exp(-i V dt)})
        self._lz_cache = (None, 0.0, {})  # (X array, rotation coefficient, {dt: factors})

    def step(self, grid, dt):
        """Advance time by one step dt.

        Parameters
        ----------
        grid : Grid object
            The grid that holds all information needed to advance time.
        dt : complex
            Time step.
        """

        self._steps(grid, dt, 1)

    def propagate(self, grid, dt, n_steps, callback=None, every=1):
        """Do several time steps.

        Parameters
        ----------
        grid : Grid object
            The grid to be propagated.
        dt : complex
            Time step.
        n_steps : int
            Number of steps.
        callback : callable or sequence of callables, optional
            Called as ``callback(grid)`` after every ``every`` steps, e.g. an
            analyzer.
        every : int, optional
            Callback interval.
        """

        callbacks = [] if callback is None else [callback] if callable(callback) else list(callback)
        n_steps = int(n_steps)
        done = 0
        while done < n_steps:
            # steps up to the next callback or renormalization
            n = n_steps - done
            if callbacks:
                n = min(n, every - done % every)
            if self._renormalize_every:
                n = min(n, self._renormalize_every - self._stepcount % self._renormalize_every)
            if self.damping:
                n = min(n, 64)  # restore the norm before it decays too far
            self._steps(grid, dt, n)
            done += n
            if callbacks and done % every == 0:
                for cb in callbacks:
                    cb(grid)

    def _steps(self, grid, dt, n):
        """Do n steps, merging adjacent potential half steps."""

        if self.order > 2 and np.imag(dt) != 0.0:
            raise ValueError(f"order={self.order} needs a real time step")
        if self.damping and np.imag(dt) != 0.0:
            raise ValueError("damping needs a real time step")
        # real steps keep their sign (backward propagation); in imaginary time, grid.t counts |dt|
        t_step = np.real(dt) if np.imag(dt) == 0.0 else np.abs(dt)
        if self.damping:
            dt = np.real(dt) * (1.0 - 1j * self.damping)
        norm_before = grid.psi_norm
        if grid.update_pot and grid._pot_t != grid.t:
            grid.update_potential(grid.t)
        # one step is the composition S(c_1 dt) ... S(c_m dt) of Strang steps;
        # the potential half steps between two of them are merged
        coeffs = self._coeffs
        m = len(coeffs)
        self._apply_potential_part(grid, coeffs[0] * dt / 2.0)
        for i in range(n * m):
            c = coeffs[i % m]
            if getattr(grid, "time_dependent_lz", False):
                grid.set_lz_time(grid.t + c * t_step / 2)  # midpoint value keeps the splitting second order
            self._apply_kinetic_part(grid, c * dt)
            grid.t = grid.t + c * t_step
            if grid.update_pot:
                grid.update_potential(grid.t)
            c_next = coeffs[(i + 1) % m] if i < n * m - 1 else 0.0
            weight = (c + c_next) / 2.0
            self._apply_potential_part(grid, weight * dt, limit_growth=weight < 0.0)
        self._stepcount += n

        # estimate ground state energy in case of imaginary time evolution:
        # once the evolution has converged to the ground state, one step
        # multiplies psi by exp(-E_0 tau), cmp. Koeberle, Dissertation (2011),
        # p. 36
        if self.damping:
            grid._psi *= norm_before / grid.psi_norm
        elif np.imag(dt) < 0.0:
            self.ground_state_energy = np.log(grid.psi_norm / norm_before) / (n * np.imag(dt))
            log.debug("Current ground state energy estimate E_0 = %s", self.ground_state_energy)

        if self._renormalize_every and self._stepcount % self._renormalize_every == 0:
            grid.renormalize_psi()

    def _apply_potential_part(self, grid, dt, limit_growth=False):
        """Apply potential energy operator part of the propagator in position
        space (where the position operator is diagonal). ``limit_growth`` is
        set in the backward substeps of the higher orders, see
        :func:`_limit_growth`.
        """

        if getattr(grid, "n_components", 1) > 1:
            grid.apply_potential_step(dt, limit_growth=limit_growth)
            return
        if grid.is_nonlinear:
            # Gross-Pitaevskii: |psi| does not change in this step, so the
            # nonlinear phase is exact; in imaginary time the density is
            # taken normalized, as for the renormalized state
            xp = grid.xp
            rho = xp.abs(grid.psi) ** 2
            if np.imag(dt) != 0.0:
                rho /= xp.sum(rho) * grid.dV
            potential = grid.V + (grid.g * rho if not grid.mean_field else grid.mean_field_potential(rho))
            exponent = -1j * potential * dt
            if limit_growth:
                exponent = _limit_growth(exponent, xp)
            grid.psi *= xp.exp(exponent).astype(grid.dtype, copy=False)
            return
        V, factors = self._pot_cache
        if V is not grid.V:  # the grid creates a new array on each update
            factors = {}
            self._pot_cache = (grid.V, factors)
        key = (dt, limit_growth)
        if key not in factors:
            exponent = -1j * grid.V * dt
            if limit_growth:
                exponent = _limit_growth(exponent, grid.xp)
            factors[key] = grid.xp.exp(exponent).astype(grid.dtype, copy=False)
        grid.psi *= factors[key]

    def _apply_kinetic_part(self, grid, dt):
        """Apply kinetic energy operator part of the propagation.
        Use momentum representation in which the momentum operator is diagonal.

        Fourier transform -> Apply kinetic energy operator part
        -> inverse Fourier transform.
        """

        if getattr(grid, "kinetic_matrix", None) is not None:
            grid.apply_kinetic_step(dt)
            return
        if getattr(grid, "lz_coefficient", 0.0):
            self._apply_kinetic_lz(grid, dt)
            return
        k_squared, factors = self._kin_cache
        if k_squared is not grid.k_squared:
            factors = {}
            self._kin_cache = (grid.k_squared, factors)
        if dt not in factors:
            factors[dt] = grid.xp.exp(-1j * grid.k_squared * dt / 2.0).astype(grid.dtype)
        axes = getattr(grid, "fft_axes", None)  # spatial axes of a multi-component psi
        if grid.xp is not np:  # e.g. cupy: its own FFT
            Psi = grid.xp.fft.fftn(grid.psi, axes=axes)
            Psi *= factors[dt]
            grid._psi = grid.xp.fft.ifftn(Psi, axes=axes)
            return
        Psi = scipy.fft.fftn(grid.psi, axes=axes, workers=self.workers)
        Psi *= factors[dt]
        grid._psi = scipy.fft.ifftn(Psi, axes=axes, workers=self.workers, overwrite_x=True)

    def _apply_kinetic_lz(self, grid, dt):
        r"""Kinetic step with the rotation term $-wL_z = w\,y\,p_x - w\,x\,p_y$:
        $e^{-iA\Delta t/2}e^{-iB\Delta t}e^{-iA\Delta t/2}$ with
        $A = p_x^2/2 + w\,y\,p_x$ (exact in the $(k_x, y)$ representation) and
        $B = p_y^2/2 - w\,x\,p_y$ (exact in $(x, k_y)$)."""

        if grid.xp is not np:
            raise NotImplementedError("rotation and magnetic fields run with NumPy arrays only")
        w = grid.lz_coefficient
        X, w_cached, factors = self._lz_cache
        if X is not grid.X or w_cached != w:
            factors = {}
            self._lz_cache = (grid.X, w, factors)
        if dt not in factors:  # one entry per substep length, e.g. three for order=4
            kx, ky = grid.kx_vals[:, None], grid.ky_vals[None, :]
            factors[dt] = (
                np.exp(-1j * (kx**2 / 2 + w * grid.Y * kx) * dt / 2).astype(grid.dtype),
                np.exp(-1j * (ky**2 / 2 - w * grid.X * ky) * dt).astype(grid.dtype),
            )
        half_x, full_y = factors[dt]
        fft, ifft, workers = scipy.fft.fft, scipy.fft.ifft, self.workers
        psi = ifft(half_x * fft(grid.psi, axis=-2, workers=workers), axis=-2, workers=workers, overwrite_x=True)
        psi = ifft(full_y * fft(psi, axis=-1, workers=workers), axis=-1, workers=workers, overwrite_x=True)
        grid._psi = ifft(half_x * fft(psi, axis=-2, workers=workers), axis=-2, workers=workers, overwrite_x=True)


def _limit_growth(exponent, xp=np):
    """Limit the real part of ``exponent`` to 0.3. In a backward substep an
    absorber gives exp(+eta |dt|), which overflows where eta is large.

    The limit is empirical: with 1, order 6 is unstable for some time steps;
    below 0.1, the absorption differs from that of order 2."""

    return xp.minimum(exponent.real, 0.3) + 1j * exponent.imag


def _triple_jump(order):
    """Coefficients c_j of a symmetric composition of Strang steps of the
    given order, from Yoshida's triple jump (Phys. Lett. A 150, 262 (1990)).
    """

    coeffs = [1.0]
    for p in range(2, order, 2):  # raise the order from p to p + 2
        w1 = 1.0 / (2.0 - 2.0 ** (1.0 / (p + 1)))
        w0 = 1.0 - 2.0 * w1
        coeffs = [c * w for w in (w1, w0, w1) for c in coeffs]
    return coeffs
