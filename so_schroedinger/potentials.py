"""Potentials for wavepacket time propagation.

All potentials are evaluated through ``V(x, t)``, where ``x`` may be a scalar
or a NumPy array of positions. The return value is complex: an imaginary part
acts as an absorber.
"""

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.special import expit

# list of exported names:
__all__ = [
    "Potential",
    "Potential1d",
    "PotentialSuperposition",
    "PotentialSuperposition1d",
    "ScaledPotential",
    "ShiftedPotential",
    "FunctionPotential",
    "SoftCoulomb",
    "ConstantPotential",
    "BoxPotential",
    "SmoothedBoxPotential",
    "WellPotential1d",
    "SquareWell1d",
    "MicrocavityRadialPotential",
    "MicrocyvityRadialPotential",
    "EckartPotential1d",
    "GaussBarrier1d",
    "Ramp1d",
    "MovingRamp1d",
    "HarmOscPot",
    "MorsePotential1d",
    "LinearPotential1d",
    "CosinePotential1d",
    "InterpolatingPotential1d",
    "RandomPotential1d",
    "ExpAbsorber1d",
    "PowerAbsorber1d",
    "ManolopoulosAbsorber1d",
    "MaskAbsorber1d",
    "gaussian_random_field",
    "Potential2d",
    "HarmOscPot2d",
    "HarmOscPot3d",
    "GaussBump2d",
    "StadiumPotential2d",
    "LimaconPotential2d",
    "RandomPotential2d",
    "BoundaryAbsorber2d",
]


# -----------------------------------------------------------------------
# Potentials
class Potential:
    r"""Base class for potentials. All potentials should inherit from this
    class.

    Derived classes set the attribute ``is_time_dependent`` and implement
    ``V(r, t)``, which must accept array-valued positions.
    """

    is_time_dependent = True  # unless overwritten by subclass

    def V(self, r, t):
        """Potential V(r,t)."""

        raise NotImplementedError("Call V() in derived classes!")

    # potential algebra: V1 + V2, V1 - V2, 2 * V, f(t) * V, V.shifted(dx)
    def __add__(self, other):
        if not isinstance(other, Potential):
            if np.isscalar(other):
                other = ConstantPotential(other)
            else:
                return NotImplemented
        return PotentialSuperposition([self, other])

    def __radd__(self, other):
        if np.isscalar(other) and other == 0:  # makes sum([V1, V2, ...]) work
            return self
        return self.__add__(other)

    def __neg__(self):
        return ScaledPotential(self, -1.0)

    def __sub__(self, other):
        if not isinstance(other, Potential):
            if np.isscalar(other):
                return self + (-other)
            return NotImplemented
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, factor):
        if isinstance(factor, Potential):
            return NotImplemented
        return ScaledPotential(self, factor)

    __rmul__ = __mul__

    def __truediv__(self, divisor):
        if callable(divisor) or isinstance(divisor, Potential):
            return NotImplemented
        return ScaledPotential(self, 1.0 / divisor)

    def shifted(self, shift):
        r"""This potential moved by ``shift``, $V(r - s(t))$.

        Parameters
        ----------
        shift : float, tuple of float or callable
            Displacement; a tuple ``(dx, dy)`` in 2d, or a function of time
            ``shift(t)`` returning either for a moving potential.
        """

        return ShiftedPotential(self, shift)


class Potential1d(Potential):
    """Potentials in 1d."""


class PotentialSuperposition1d(Potential1d):
    """Create a superposition of several potentials."""

    def __init__(self, pots):
        r"""Create a superposition of several potentials.

        Parameters
        ----------
        pots : list
            List of potentials to be added.
        """

        self._pots = list(pots)
        self.is_time_dependent = any(pot.is_time_dependent for pot in self._pots)

        # flatten nested sums, so V1 + V2 + V3 evaluates three potentials
        flat = []
        for pot in self._pots:
            flat.extend(pot._pots if isinstance(pot, PotentialSuperposition1d) else [pot])
        self._pots = flat

    def V(self, r, t):
        return sum(pot.V(r, t) for pot in self._pots) + 0.0j


PotentialSuperposition = PotentialSuperposition1d  # works in any dimension


class ScaledPotential(Potential):
    r"""A potential times a constant or a function of time, $f(t)\,V(r, t)$.

    Usually made with ``factor * V``, e.g. ``0.5 * V`` or, for a modulated
    potential, ``(lambda t: np.cos(omega * t)) * V``.
    """

    def __init__(self, potential, factor):
        """Create a scaled potential.

        Parameters
        ----------
        potential : Potential
            The potential to be scaled.
        factor : complex or callable
            Constant factor, or a function ``factor(t)`` of time.
        """

        if isinstance(potential, ScaledPotential) and not callable(factor) and not callable(potential._factor):
            factor, potential = factor * potential._factor, potential._pot
        self._pot = potential
        self._factor = factor
        self.is_time_dependent = callable(factor) or potential.is_time_dependent

    def V(self, r, t):
        f = self._factor(t) if callable(self._factor) else self._factor
        return f * self._pot.V(r, t) + 0.0j


class ShiftedPotential(Potential):
    r"""A potential moved by a constant or time-dependent displacement,
    $V(r - s(t), t)$. Usually made with ``V.shifted(s)``."""

    def __init__(self, potential, shift):
        """Create a shifted potential.

        Parameters
        ----------
        potential : Potential
            The potential to be shifted.
        shift : float, tuple of float or callable
            Displacement (a tuple ``(dx, dy)`` in 2d), or a function of time
            ``shift(t)`` returning one.
        """

        self._pot = potential
        self._shift = shift
        self.is_time_dependent = callable(shift) or potential.is_time_dependent

    def V(self, r, t):
        s = self._shift(t) if callable(self._shift) else self._shift
        if isinstance(r, tuple):
            s = np.broadcast_to(s, (len(r),))
            r = tuple(ri - si for ri, si in zip(r, s, strict=True))
        else:
            r = np.asarray(r) - s
        return self._pot.V(r, t) + 0.0j


class FunctionPotential(Potential):
    """A potential from a plain function, in any dimension.

    >>> bouncer = so.FunctionPotential(lambda x: g * np.abs(x))
    >>> trap = so.FunctionPotential(lambda r, t: (1 + 0.1 * np.sin(t)) * (r[0]**2 + r[1]**2) / 2, time_dependent=True)
    """

    def __init__(self, func, time_dependent=False):
        """Create a potential from a function.

        Parameters
        ----------
        func : callable
            ``func(r)``, or ``func(r, t)`` if ``time_dependent``; ``r`` is an
            array in 1d and a tuple ``(X, Y)`` in 2d.
        time_dependent : bool, optional
            Whether ``func`` takes the time as second argument.
        """

        self._func = func
        self.is_time_dependent = bool(time_dependent)

    def V(self, r, t):
        if self.is_time_dependent:
            return np.asarray(self._func(r, t)) + 0.0j
        return np.asarray(self._func(r)) + 0.0j


class ConstantPotential(Potential1d):
    """Constant Potential for free particle propagation."""

    is_time_dependent = False

    def __init__(self, V0):
        """Create constant potential V0."""

        self._V0 = V0

    def V(self, r, t):
        shape = np.shape(r[0]) if isinstance(r, tuple) else np.shape(r)
        return np.full(shape, self._V0, dtype=complex)


class BoxPotential(Potential1d):
    """A box potential of given position, width and height."""

    is_time_dependent = False

    def __init__(self, pos, width, height):
        """Create a box potential in one dimension.

        Parameters
        ----------
        pos : float
            Center position.
        width : float
            Half width of box.
        height : float
            Height of the box (may be negative).
        """

        self._pos, self._width, self._height = float(pos), float(width), float(height)

    def V(self, x, t):
        return np.where(np.abs(np.asarray(x) - self._pos) <= self._width, self._height, 0.0) + 0.0j


class SmoothedBoxPotential(Potential1d):
    r"""A smoothed box potential of given position, width and height.
    The potential is $V = H \exp(-(|x_0 - x|/b)^N)$.
    """

    is_time_dependent = False

    def __init__(self, pos, width, height, exponent=18):
        """Create smoothed box potential in 1d.

        Parameters
        ----------
        pos : float
            Center position.
        width : float
            Width of box.
        height : float
            Height of the box (may be negative).
        exponent : integer
            Integer exponent that determines the slope of the box' side walls.
        """

        self._pos, self._width, self._height = float(pos), float(width), float(height)
        self._exp = int(exponent)

    def V(self, x, t):
        return self._height * np.exp(-((np.abs(self._pos - np.asarray(x)) / self._width) ** self._exp)) + 0.0j


class WellPotential1d(Potential1d):
    """A quantum well potential."""

    is_time_dependent = False

    def __init__(self, pos, width, V0, V_wall, d=-1.0, V_ext=0.0):
        r"""Create a (symmetric) quantum well potential of given position,
        width, well potential, wall "height", and, optionally, wall thickness.

        Parameters
        ----------
        pos : float
            center coordinate of well
        width : float
            width of well
        V0 : float
            Potential inside the well.
        V_wall : float
            Wall potential
        d : float, optional
            Wall thickness. Negative values correspond to infinite thickness.
        V_ext : float, optional
            Potential beyond the walls of the well. Relevant only for finite
            wall thickness.
        """

        self._x0, self._width = float(pos), float(width)
        self._V0, self._V_wall, self._V_ext = float(V0), float(V_wall), float(V_ext)
        self._d = float(d)

    def V(self, r, t):
        """Well potential at r, t."""

        dist = np.abs(np.asarray(r) - self._x0)
        outside = self._V_ext if self._d > 0.0 else self._V_wall
        wall_edge = self._width / 2.0 + (self._d if self._d > 0.0 else np.inf)
        return np.where(dist <= self._width / 2.0, self._V0, np.where(dist <= wall_edge, self._V_wall, outside)) + 0.0j


class SquareWell1d(Potential1d):
    """A "square well": a parabola inside a region of given width, continued
    by constant potentials to each side.
    """

    is_time_dependent = False

    def __init__(self, x0, omega, width, V0, well=True):
        r"""Create a "square well" potential.

        Parameters
        ----------
        x0 : float
            Center position.
        omega : float
            Harmonic oscillator frequency.
        width : float
            Width a the well.
        V0 : float
            Potential at the crest of the parabola. The outside potential is
            determined by the width. It is chosen such that that V is continuous.
        well : boolean
            If True, the outside potential is higher than the crest potential,
            thus, a well is formed. If False, a bump potential is created.

        Note
        ----
        If you want an oscillator frequency that gives you a specific V_outside
        for given width and V0, use this formula:
        omega = sqrt(2(V_1 - V_0)/(sign*(d/2)^2)).
        """

        self._x0, self._omega, self._width = float(x0), float(omega), float(width)
        self._V0, self._parab_sign = float(V0), +1.0 if well else -1.0
        self._V1 = self._parab_sign * 0.5 * self._omega**2 * (self._width / 2.0) ** 2 + self._V0

    def V(self, x, t):
        dx = np.asarray(x) - self._x0
        return (
            np.where(
                np.abs(dx) <= self._width / 2.0, 0.5 * self._parab_sign * self._omega**2 * dx**2 + self._V0, self._V1
            )
            + 0.0j
        )


class MicrocavityRadialPotential(Potential1d):
    """The radial potential as used in microcavity optics of the circle."""

    is_time_dependent = False

    def __init__(self, R, n, k, m):
        r"""Create a microcavity style radial potential $V = k^2(1 - n^2(r))
        + m^2/r^2$. A refractive index of $n$ is assumed inside the cavity,
        whereas air ($n=1$) is assumed on the outside.

        Parameters
        ----------
        R : float
            Cavity radius.
        n : float
            Refractive index of semiconductor.
        k : float
            Wavenumber (acts like a shape parameter).
        m : int
            Rotational mode number.
        """

        self._R, self._n, self._k = float(R), float(n), float(k)
        self._m_square = float(int(m)) ** 2

    def V(self, x, t):
        x = np.asarray(x, dtype=float)
        return np.where(x < self._R, self._k**2 * (1.0 - self._n**2), 0.0) + self._m_square / x**2 + 0.0j


MicrocyvityRadialPotential = MicrocavityRadialPotential  # old (misspelled) name


class EckartPotential1d(Potential1d):
    r"""The symmetric Eckart (Pöschl-Teller) barrier
    $V = V_0\,\mathrm{sech}^2(\alpha (x - x_0))$.

    Its transmission probability is known exactly; for $8V_0 > \alpha^2$,

    $$T(E) = \frac{\sinh^2(\pi k/\alpha)}{\sinh^2(\pi k/\alpha)
    + \cosh^2\big(\tfrac{\pi}{2}\sqrt{8V_0/\alpha^2 - 1}\big)},\qquad k = \sqrt{2E},$$

    which makes it a good test of tunneling calculations.
    """

    is_time_dependent = False

    def __init__(self, x0, V0, alpha):
        r"""Create an Eckart barrier $V = V_0\,\mathrm{sech}^2(\alpha (x - x_0))$.

        Parameters
        ----------
        x0 : float
            Center position of the bump.
        V0 : float
            Height of the bump.
        alpha : float
            Inverse width of the bump.

        Notes
        -----
        Reference: Eckart, Phys. Rev. 35, 1303 (1930). Up to version 0.5.0,
        this class computed $V_0\,\mathrm{sech}(\alpha (x - x_0)^2)$ instead.
        """

        self._x0, self._V0, self._alpha = float(x0), float(V0), float(alpha)

    def V(self, x, t):
        return self._V0 / np.cosh(self._alpha * (np.asarray(x) - self._x0)) ** 2 + 0.0j


class GaussBarrier1d(Potential1d):
    r"""A Gaussian bump in $1d$."""

    is_time_dependent = False

    def __init__(self, x0, V0, sigma):
        r"""Create a Gaussian bump $V(x) = V_0 \exp(-(x-x_0)^2/2\sigma^2)$.

        Parameters
        ----------
        x0 : float
            Center position of the Gaussian bump.
        V0 : float
            Height of the bump.
        sigma : float
            Width or standard deviation of the potential bump.
        """

        self._x0, self._V0, self._sigma_square = float(x0), float(V0), float(sigma) ** 2

    def V(self, x, t):
        return self._V0 * np.exp(-((np.asarray(x) - self._x0) ** 2) / (2 * self._sigma_square)) + 0.0j


class Ramp1d(Potential1d):
    """A ramp potential."""

    is_time_dependent = False

    def __init__(self, x0, V0, alpha, uphill):
        r"""Create a ramp potential $V = V_0/2 (1 + \tanh((x-x_0)/(2\alpha)))$.

        Parameters
        ----------
        x0 : float
            Center position of the ramp.
        V0 : float
            Height of the ramp.
        alpha : float
            Shape parameter. The smaller the value, the steeper the ramp.
        uphill : boolean
            If True, the potential is uphill. Is False, it goes "downhill".

        Notes
        -----
        A Bohmian investigation of this potential can be found in
        Poirier, J. Chem. Phys. 124, 034116 (2006).
        """

        self._x0, self._V0, self._alpha = float(x0), float(V0), float(alpha)
        self._sign = +1.0 if uphill else -1.0

    def V(self, x, t):
        return self._V0 / 2 * (1 + np.tanh(self._sign * (np.asarray(x) - self._x0) / (2 * self._alpha))) + 0.0j


class MovingRamp1d(Potential1d):
    """A moving ramp potential."""

    is_time_dependent = True

    def __init__(self, x0, V0, alpha, uphill, motion_type, frequency, motion_ampl, phase):
        r"""Create a moving ramp potential $V = V_0/2 (1 +
        \tanh((x-x_0(t))/(2\alpha)))$.

        Use this to construct a Fermi accelerator.

        Parameters
        ----------
        x0 : float
            Center position of the ramp.
        V0 : float
            Height of the ramp.
        alpha : float
            Shape parameter. The smaller the value, the steeper the ramp.
        uphill : boolean
            If True, the potential is uphill. Is False, it goes "downhill".
        motion_type : string
            "sin" for $sin(\omega t)$ time dependence (only option so far).
        frequency : float
            Frequency of oscillation.
        motion_ampl : float
            Amplitude of ramp position oscillation.
        phase : float
            Phase of oscillation.
        """

        if motion_type != "sin":
            raise NotImplementedError("Only motion_type='sin' is implemented.")

        self._x0, self._V0, self._alpha = float(x0), float(V0), float(alpha)
        self._motion_type = motion_type
        self._omega, self._A, self._phi0 = float(frequency), float(motion_ampl), float(phase)
        self._sign = +1.0 if uphill else -1.0

    def V(self, x, t):
        x0 = self._x0 + self._A * np.sin(self._omega * t + self._phi0)
        return self._V0 / 2 * (1 + np.tanh(self._sign * (np.asarray(x) - x0) / (2 * self._alpha))) + 0.0j


class HarmOscPot(Potential1d):
    r"""Harmonic oscillator potential $V = \omega_0^2 x^2/2$."""

    is_time_dependent = False

    def __init__(self, omega0, x0=0.0):
        r"""Create harmonic oscillator potential $V = \omega_0^2 (x-x_0)^2/2$
        in 1d.

        Parameters
        ----------
        omega0 : float
            Harmonic oscillator frequency.
        x0 : float, optional
            Center position.
        """

        self._omega0, self._x0 = float(omega0), float(x0)

    def V(self, x, t):
        return 0.5 * self._omega0**2 * (np.asarray(x) - self._x0) ** 2 + 0.0j


class MorsePotential1d(Potential1d):
    r"""The Morse potential $V = D\,\big(1 - e^{-a(x - x_e)}\big)^2$ of a
    diatomic molecule, with dissociation energy $D$ and range $1/a$.

    Its bound levels are known exactly (for the reduced mass $m = 1$):

    $$E_n = \omega\,(n + \tfrac12) - \chi\,(n + \tfrac12)^2,\qquad
    \omega = a\sqrt{2D},\quad \chi = a^2/2,$$

    for $n + \frac12 < \sqrt{2D}/a$; see :meth:`levels`.
    """

    is_time_dependent = False

    def __init__(self, D, a, x_e=0.0):  # noqa: N803 (D as in the literature)
        """Create a Morse potential.

        Parameters
        ----------
        D : float
            Dissociation energy (depth of the well), > 0.
        a : float
            Inverse range, > 0.
        x_e : float, optional
            Equilibrium position (bottom of the well).

        Notes
        -----
        Reference: Morse, Phys. Rev. 34, 57 (1929).
        """

        if D <= 0 or a <= 0:
            raise ValueError("D and a must be positive")
        self.D, self.a, self.x_e = float(D), float(a), float(x_e)

    @property
    def omega(self):
        r"""Harmonic frequency $\omega = a\sqrt{2D}$ at the bottom of the well."""
        return self.a * np.sqrt(2 * self.D)

    @property
    def chi(self):
        r"""Anharmonicity $\chi = a^2/2$."""
        return self.a**2 / 2

    @property
    def n_bound(self):
        r"""Number of bound levels, $\lfloor\sqrt{2D}/a - \frac12\rfloor + 1$."""
        return int(np.floor(np.sqrt(2 * self.D) / self.a - 0.5)) + 1

    def levels(self, n=None):
        r"""Exact energies $E_0, E_1, \dots$ of the first ``n`` bound levels
        (all of them by default), measured from the bottom of the well."""

        n = self.n_bound if n is None else min(int(n), self.n_bound)
        m = np.arange(n) + 0.5
        return self.omega * m - self.chi * m**2

    def V(self, x, t):
        return self.D * (1.0 - np.exp(-self.a * (np.asarray(x) - self.x_e))) ** 2 + 0.0j


class LinearPotential1d(Potential1d):
    r"""Linear potential $V = F\,(x - x_0)$ of a constant force $-F$, e.g.
    gravity, a static electric field or a tilted lattice. Times a function of
    time, ``(lambda t: E(t)) * LinearPotential1d(1.0)`` is a laser field in
    the dipole approximation (length gauge)."""

    is_time_dependent = False

    def __init__(self, F, x0=0.0):
        """Create a linear potential.

        Parameters
        ----------
        F : float
            Slope; the force on the particle is -F.
        x0 : float, optional
            Position where the potential is zero.
        """

        self._F, self._x0 = float(F), float(x0)

    def V(self, x, t):
        return self._F * (np.asarray(x) - self._x0) + 0.0j


class SoftCoulomb(Potential):
    r"""Soft-core Coulomb potential $V = -Z/\sqrt{|\mathbf{r} - \mathbf{r}_0|^2 + a^2}$
    in 1d, 2d or 3d, the standard model atom for strong field physics.

    In 1d with $Z = 1$ and $a^2 = 2$ the ground state energy is $-0.5$, the
    ionization potential of hydrogen; in 2d, $a^2 = 0.64$ gives the same.
    """

    is_time_dependent = False

    def __init__(self, Z=1.0, a=1.4142135623730951, center=0.0):
        r"""Create a soft-core Coulomb potential.

        Parameters
        ----------
        Z : float, optional
            Charge of the core.
        a : float, optional
            Softening length, $\sqrt{2}$ by default.
        center : float or tuple of float, optional
            Position of the core; a tuple in 2d and 3d (a number means a
            shift along $x$).
        """

        self.Z, self.a = float(Z), float(a)
        self.center = center

    def V(self, r, t):
        if isinstance(r, tuple):
            center = (self.center,) + (0.0,) * (len(r) - 1) if np.isscalar(self.center) else self.center
            r2 = sum((ri - ci) ** 2 for ri, ci in zip(r, center, strict=True))
        else:
            r2 = (np.asarray(r) - self.center) ** 2
        return -self.Z / np.sqrt(r2 + self.a**2) + 0.0j


class CosinePotential1d(Potential1d):
    r"""Periodic potential $V = V_0 \cos(2\pi (x - x_0)/a)$, e.g. an optical
    lattice or, on a grid over $[0, 2\pi)$ with $a = 2\pi$, a pendulum."""

    is_time_dependent = False

    def __init__(self, V0, a, x0=0.0):
        """Create a cosine potential.

        Parameters
        ----------
        V0 : float
            Amplitude; the depth from maximum to minimum is 2 V0.
        a : float
            Period (lattice constant).
        x0 : float, optional
            Position of a maximum (a minimum for V0 < 0).
        """

        self._V0, self._a, self._x0 = float(V0), float(a), float(x0)

    def V(self, x, t):
        return self._V0 * np.cos(2 * np.pi * (np.asarray(x) - self._x0) / self._a) + 0.0j


class InterpolatingPotential1d(Potential1d):
    """Interpolating polynomial potential defined by a set of points."""

    is_time_dependent = False

    def __init__(self, points):
        r"""Create a polynomial potential that interpolates the given points.

        Parameters
        ----------
        points : list
            List of tuples (x_i, y_i).
        """

        x, y = zip(*points, strict=True)
        self._interpol_poly = BarycentricInterpolator(x, y)

    def V(self, x, t):
        return self._interpol_poly(x) + 0.0j


def gaussian_random_field(shape, spacing, corr_func, rng=None):
    r"""Draw a real Gaussian random field with a given autocorrelation
    function on a periodic grid.

    By the Wiener-Khinchin theorem, the power spectrum of the field is the
    Fourier transform of its autocorrelation function. White noise is filtered
    with the square root of that spectrum, which leaves the desired
    correlations.

    Parameters
    ----------
    shape : tuple of int
        Number of grid points per dimension.
    spacing : tuple of float
        Grid spacing per dimension.
    corr_func : callable
        Correlation function ``C(*lags)``, called with one array of lags per
        dimension.
    rng : numpy.random.Generator or int, optional
        Random number generator or seed.

    Returns
    -------
    field : array
        Field with zero mean and unit standard deviation.
    """

    rng = np.random.default_rng(rng)
    shape = tuple(int(n) for n in np.atleast_1d(shape))
    spacing = tuple(float(d) for d in np.atleast_1d(spacing))
    # periodic lags 0, d, 2d, ..., -2d, -d in FFT ordering:
    lags = np.meshgrid(*[np.fft.fftfreq(n, 1.0 / n) * d for n, d in zip(shape, spacing, strict=True)], indexing="ij")
    spectrum = np.clip(np.real(np.fft.fftn(corr_func(*lags))), 0.0, None)
    noise = rng.standard_normal(shape)
    field = np.real(np.fft.ifftn(np.sqrt(spectrum) * np.fft.fftn(noise)))
    field -= field.mean()
    return field / field.std()


def _normalized(field, normalize):
    if normalize == "max":
        return field / np.max(np.abs(field))
    elif normalize == "std":
        return field / np.std(field)
    raise ValueError("normalize must be 'max' or 'std'")


class RandomPotential1d(Potential1d):
    r"""Create a random potential from a given autocorrelation function."""

    is_time_dependent = False

    def __init__(self, corr_func, x, V0, rng=None, normalize="max"):
        """Create random potential.

        Parameters
        ----------
        corr_func : callable
            Correlation function C(dx); must accept arrays.
        x : array
            The (equidistant) grid values.
        V0 : float
            Amplitude of the potential, see ``normalize``.
        rng : numpy.random.Generator or int, optional
            Random number generator or seed for reproducible potentials.
        normalize : {"max", "std"}, optional
            Scale the potential such that its maximum absolute value
            ("max") or its standard deviation ("std") equals V0.
        """

        self._x = np.asarray(x, dtype=float)
        field = gaussian_random_field(len(self._x), self._x[1] - self._x[0], corr_func, rng)
        self._values = V0 * _normalized(field, normalize)

    def V(self, x, t):
        return np.interp(x, self._x, self._values) + 0.0j


# absorbing potentials:
class ExpAbsorber1d(Potential1d):
    """Absorbing complex potential.

    A complex potential with negative real part absorbs better (the negative
    real part increases kinetic energy and decreases the de Broglie
    wavelength, which makes absorption easier). Use a negative imaginary part
    for absorption.

    Compare e.g. Hussain and Roberts, Phys. Rev. A 63, 012703 (2000).
    """

    is_time_dependent = False

    def __init__(self, A_real, A_imag, lreal, limag, x0, x1, absorb_left=True, absorb_right=True):
        """Create absorbing complex potential in 1d.

        Parameters
        ----------
        A_real, A_imag : float
            Amplitudes of real and imaginary part.
        lreal : float
            Accelerating length of potential.
        limag  : float
            Absorbing length of potential.
        x0, x1 : float
            Outer points of spatial grid.
        absorb_left, absorb_right : bool, optional
            Absorb on the left respectively right boundary of the grid.
        """

        self._lreal, self._limag = float(lreal), float(limag)
        self._x0, self._x1 = float(x0), float(x1)
        self._A_real, self._A_imag = float(A_real), float(A_imag)
        self._alpha_r = np.log(999000) / self._lreal
        self._A_left = 1.0 if absorb_left else 0.0
        self._A_right = 1.0 if absorb_right else 0.0

    def V(self, x, t):
        x = np.asarray(x, dtype=float)
        real = self._A_real * (
            self._A_left * expit(-self._alpha_r * (x - (self._x0 + self._lreal)))
            + self._A_right * expit(self._alpha_r * (x - (self._x1 - self._lreal)))
        )
        imag = self._A_imag * (
            self._A_left * np.exp(-np.abs(x - self._x0) / self._limag)
            + self._A_right * np.exp(-np.abs(x - self._x1) / self._limag)
        )
        return real + 1j * imag


class _EdgeAbsorber1d(Potential1d):
    r"""Absorbing layers of width $w$ at the edges of a 1d grid.

    Derived classes implement ``_profile(u)`` for the depth
    $u = (w - d)/w$ into a layer, with $d$ the distance to the edge: $u = 0$
    at the inner end of the layer and $u = 1$ at the edge.
    """

    is_time_dependent = False

    def __init__(self, width, x0, x1, absorb_left=True, absorb_right=True):
        self.width = float(width)
        self._x0, self._x1 = float(x0), float(x1)
        self._left, self._right = bool(absorb_left), bool(absorb_right)

    def V(self, x, t):
        x = np.asarray(x, dtype=float)
        V = np.zeros(x.shape, dtype=complex)
        for absorb, d in ((self._left, x - self._x0), (self._right, self._x1 - x)):
            if absorb:
                inside = d < self.width
                V[inside] += self._profile(1.0 - d[inside] / self.width)
        return V

    def _profile(self, u):
        raise NotImplementedError


class PowerAbsorber1d(_EdgeAbsorber1d):
    r"""Complex absorbing potential $-i\eta\,u^n$ in layers at the edges,
    $u$ rising from 0 to 1 across a layer of width $w$; the 1d counterpart of
    ``BoundaryAbsorber2d`` (which has $n = 2$).

    Slow waves are reflected by the onset of the potential, fast ones are
    transmitted through the layer (and come back from the other side of the
    periodic grid); for a given width, $\eta$ trades one for the other. The
    reflection is smallest for wavelengths much shorter than $w$. Cmp. Riss
    and Meyer, J. Phys. B 28, 1475 (1995).
    """

    def __init__(self, width, strength, x0, x1, power=2, absorb_left=True, absorb_right=True):
        """Create absorbing layers.

        Parameters
        ----------
        width : float
            Width w of each layer.
        strength : float
            Maximum absorption rate eta (positive), reached at the edge.
        x0, x1 : float
            Grid boundaries.
        power : float, optional
            Exponent n.
        absorb_left, absorb_right : bool, optional
            Absorb at the left respectively right boundary of the grid.
        """

        super().__init__(width, x0, x1, absorb_left, absorb_right)
        self.strength, self.power = float(strength), float(power)

    def _profile(self, u):
        return -1j * self.strength * u**self.power


class ManolopoulosAbsorber1d(_EdgeAbsorber1d):
    r"""Transmission-free complex absorbing potential of Manolopoulos,
    J. Chem. Phys. 117, 9552 (2002).

    The potential $-i\,\frac{1}{2}(2\pi/w)^2 f(y)$ with
    $f(y) = ay - by^3 + 4/(c - y)^2 - 4/(c + y)^2$ and $y = c\,u$ diverges
    at the edge, so nothing is transmitted. The width is fixed by the lowest
    energy to absorb, $w = c/(2\delta k_\mathrm{min})$ with
    $E_\mathrm{min} = k_\mathrm{min}^2/2$; for $\delta = 0.2$ the
    reflection is below 1% for all $E > E_\mathrm{min}$ and falls rapidly
    with energy. The constants are $c = 2.62206$, $a = 1 - 16/c^3$ and
    $b = (1 - 17/c^3)/c^2$.

    Use it at the edges of the grid. The divergence is cut off at a large
    finite value, so the grid point on the edge just sets $\psi = 0$ in
    each step.
    """

    c = 2.62206

    def __init__(self, E_min, x0, x1, delta=0.2, absorb_left=True, absorb_right=True):
        r"""Create absorbing layers.

        Parameters
        ----------
        E_min : float
            Lowest kinetic energy that is absorbed well.
        x0, x1 : float
            Grid boundaries.
        delta : float, optional
            Accuracy parameter; smaller values give a wider layer and less
            reflection near $E_\mathrm{min}$.
        absorb_left, absorb_right : bool, optional
            Absorb at the left respectively right boundary of the grid.
        """

        self.E_min, self.delta = float(E_min), float(delta)
        k_min = np.sqrt(2 * self.E_min)
        super().__init__(self.c / (2 * self.delta * k_min), x0, x1, absorb_left, absorb_right)

    def _profile(self, u):
        c = self.c
        a, b = 1 - 16 / c**3, (1 - 17 / c**3) / c**2
        y = c * np.minimum(u, 1 - 1e-6)
        f = a * y - b * y**3 + 4 / (c - y) ** 2 - 4 / (c + y) ** 2
        return -0.5j * (2 * np.pi / self.width) ** 2 * f


class MaskAbsorber1d(_EdgeAbsorber1d):
    r"""Multiply $\psi$ by the mask $\cos^{p}(\pi u/2)$ once per time step,
    written as the complex potential $i\ln(\cos^{p}(\pi u/2))/\Delta t$.

    Masks are popular in strong-field physics, often with $p = 1/8$, cmp.
    Krause, Schafer and Kulander, Phys. Rev. A 45, 4998 (1992). Since the
    mask acts once per step, its effect depends on the time step: use it
    with the ``dt`` it was made for (with ``SplitOperator(order=4)`` the
    substeps still add up to one mask per step).

    Parameters
    ----------
    width : float
        Width w of each layer.
    dt : float
        Time step of the propagation.
    x0, x1 : float
        Grid boundaries.
    power : float, optional
        Exponent p.
    absorb_left, absorb_right : bool, optional
        Absorb at the left respectively right boundary of the grid.
    """

    def __init__(self, width, dt, x0, x1, power=1 / 8, absorb_left=True, absorb_right=True):
        super().__init__(width, x0, x1, absorb_left, absorb_right)
        self.dt, self.power = float(dt), float(power)

    def _profile(self, u):
        mask = np.cos(np.pi / 2 * u) ** self.power  # cos(pi/2) is 6e-17 in floating point, not 0
        return 1j * np.log(mask) / self.dt


# -----------------------------------------------------------------------
# 2d potentials: evaluated as V(r, t) with r = (X, Y)
class Potential2d(Potential):
    """Potentials in 2d. ``V(r, t)`` takes ``r = (X, Y)``."""


class HarmOscPot2d(Potential2d):
    r"""Anisotropic harmonic oscillator $V = (\omega_x^2 (x-x_0)^2 + \omega_y^2 (y-y_0)^2)/2$."""

    is_time_dependent = False

    def __init__(self, omega_x, omega_y=None, x0=0.0, y0=0.0):
        self._wx = float(omega_x)
        self._wy = float(omega_x if omega_y is None else omega_y)
        self._x0, self._y0 = float(x0), float(y0)

    def V(self, r, t):
        x, y = r
        return 0.5 * (self._wx**2 * (x - self._x0) ** 2 + self._wy**2 * (y - self._y0) ** 2) + 0.0j


class HarmOscPot3d(Potential):
    r"""Anisotropic 3d harmonic oscillator
    $V = \frac12(\omega_x^2 x^2 + \omega_y^2 y^2 + \omega_z^2 z^2)$ about ``center``."""

    is_time_dependent = False

    def __init__(self, omega_x, omega_y=None, omega_z=None, center=(0.0, 0.0, 0.0)):
        self.omegas = (
            float(omega_x),
            float(omega_x if omega_y is None else omega_y),
            float(omega_x if omega_z is None else omega_z),
        )
        self.center = tuple(float(c) for c in center)

    def V(self, r, t):
        return 0.5 * sum(w**2 * (ri - c) ** 2 for w, ri, c in zip(self.omegas, r, self.center, strict=True)) + 0.0j


class GaussBump2d(Potential2d):
    r"""Gaussian bump $V = V_0 \exp(-((x-x_0)^2 + (y-y_0)^2)/2\sigma^2)$."""

    is_time_dependent = False

    def __init__(self, x0, y0, V0, sigma):
        self._x0, self._y0, self._V0, self._sigma = float(x0), float(y0), float(V0), float(sigma)

    def V(self, r, t):
        x, y = r
        return self._V0 * np.exp(-((x - self._x0) ** 2 + (y - self._y0) ** 2) / (2 * self._sigma**2)) + 0.0j


class StadiumPotential2d(Potential2d):
    r"""Bunimovich stadium: a rectangle of length $2a$ and height $2R$ capped
    by two half circles of radius $R$, centered at $(x_0, y_0)$.

    The potential is zero inside and $V_0$ outside, with walls smoothed over a
    width $w$: $V = V_0/2\,(1 + \tanh(d/w))$, where $d$ is the signed distance
    to the boundary (negative inside). With $a = 0$ the stadium is a circle,
    whose classical dynamics is integrable, while every stadium with $a > 0$
    is chaotic.
    """

    is_time_dependent = False

    def __init__(self, a, R, V0, w=0.1, x0=0.0, y0=0.0):
        """Create a stadium potential.

        Parameters
        ----------
        a : float
            Half length of the straight segments.
        R : float
            Radius of the half circles.
        V0 : float
            Potential outside.
        w : float, optional
            Width of the smoothed walls.
        x0, y0 : float, optional
            Center.
        """

        self._a, self._R, self._V0, self._w = float(a), float(R), float(V0), float(w)
        self._x0, self._y0 = float(x0), float(y0)

    def signed_distance(self, r):
        """Signed distance to the stadium boundary (negative inside)."""
        x, y = r
        x, y = np.abs(np.asarray(x) - self._x0), np.asarray(y) - self._y0
        dx = np.maximum(x - self._a, 0.0)
        return np.sqrt(dx**2 + y**2) - self._R

    def V(self, r, t):
        return 0.5 * self._V0 * (1 + np.tanh(self.signed_distance(r) / self._w)) + 0.0j


class LimaconPotential2d(Potential2d):
    r"""Billiard or dielectric cavity shaped like Pascal's limaçon,
    $\rho(\varphi) = R\,(1 + \varepsilon\cos\varphi)$ in polar coordinates
    around $(x_0, y_0)$.

    The potential is $V_\mathrm{in}$ inside and $V_\mathrm{out}$ outside,
    with walls smoothed over a width $w$:
    $V = V_\mathrm{in} + (V_\mathrm{out} - V_\mathrm{in})/2\,(1 + \tanh(d/w))$,
    where $d$ is an approximate signed distance to the boundary (negative
    inside, exact on the boundary to first order). For $\varepsilon = 0$ the
    limaçon is a circle; for $\varepsilon > 1/4$ it has a dimple at
    $\varphi = \pi$; for $\varepsilon < 1$ it has no inner loop.

    A large $V_\mathrm{out}$ gives a billiard. A well,
    $V_\mathrm{in} < V_\mathrm{out} = 0$, models a dielectric cavity: the
    Schroedinger equation $(\nabla^2 + 2(E - V))\psi = 0$ at energy
    $E = k^2/2$ is the Helmholtz equation $(\nabla^2 + n^2 k^2)\psi = 0$ of
    TM polarized light with refractive index $n$ inside and 1 outside if
    $V_\mathrm{in} = (1 - n^2) E$, see ``dielectric()``. The analogy holds
    at that one energy only: a state at energy $E'$ sees the index
    $n' = \sqrt{(E' - V_\mathrm{in})/E'}$. With $n = 3.3$ and $\varepsilon \approx 0.43$
    the limaçon combines high-Q whispering gallery modes with directional
    emission, cmp. Wiersig and Hentschel, Phys. Rev. Lett. 100, 033901 (2008).
    """

    is_time_dependent = False

    def __init__(self, R, eps, V_in, V_out=0.0, w=0.02, x0=0.0, y0=0.0):
        r"""Create a limaçon potential.

        Parameters
        ----------
        R : float
            Radius parameter.
        eps : float
            Deformation $\varepsilon$, between 0 (circle) and 1.
        V_in : float
            Potential inside.
        V_out : float, optional
            Potential outside.
        w : float, optional
            Width of the smoothed walls.
        x0, y0 : float, optional
            Pole of the limaçon, the origin of $\varphi$.
        """

        self._R, self._eps, self._w = float(R), float(eps), float(w)
        self._V_in, self._V_out = float(V_in), float(V_out)
        self._x0, self._y0 = float(x0), float(y0)

    @classmethod
    def dielectric(cls, R, eps, n, E, w=0.02, x0=0.0, y0=0.0):
        """Dielectric cavity with refractive index ``n`` in vacuum, for the
        energy ``E``: a well of depth $(n^2 - 1) E$."""

        return cls(R, eps, (1.0 - float(n) ** 2) * float(E), 0.0, w, x0, y0)

    def boundary(self, phi):
        """Points $(x, y)$ of the boundary at the polar angles ``phi``."""

        phi = np.asarray(phi, dtype=float)
        rho = self._R * (1 + self._eps * np.cos(phi))
        return self._x0 + rho * np.cos(phi), self._y0 + rho * np.sin(phi)

    def signed_distance(self, r):
        r"""Approximate signed distance to the boundary (negative inside):
        $(r - \rho(\varphi))/\sqrt{1 + (\rho'(\varphi)/r)^2}$."""

        x, y = r
        x, y = np.asarray(x) - self._x0, np.asarray(y) - self._y0
        dist, phi = np.hypot(x, y), np.arctan2(y, x)
        rho = self._R * (1 + self._eps * np.cos(phi))
        drho = -self._R * self._eps * np.sin(phi)
        return (dist - rho) / np.sqrt(1 + (drho / np.maximum(dist, 1e-12)) ** 2)

    def V(self, r, t):
        step = 0.5 * (1 + np.tanh(self.signed_distance(r) / self._w))
        return self._V_in + (self._V_out - self._V_in) * step + 0.0j


class RandomPotential2d(Potential2d):
    r"""Gaussian random potential with a given autocorrelation function.

    The potential is drawn on a periodic grid and interpolated (with periodic
    continuation) when evaluated elsewhere. Weak, smooth random potentials
    cause *branched flow*: a wave entering such a medium splits into
    narrow branches, cmp. Topinka et al., Nature 410, 183 (2001) and
    Heller, Kaplan, Dahlen, Phys. Today 74(4), 44 (2021).
    """

    is_time_dependent = False

    def __init__(self, corr_func, x, y, V0, rng=None, normalize="std"):
        """Create a random potential.

        Parameters
        ----------
        corr_func : callable
            Correlation function C(dx, dy); must accept arrays.
        x, y : array
            Equidistant grid values along x and y.
        V0 : float
            Amplitude of the potential, see ``normalize``.
        rng : numpy.random.Generator or int, optional
            Random number generator or seed.
        normalize : {"std", "max"}, optional
            Scale the potential such that its standard deviation ("std") or
            maximum absolute value ("max") equals V0.
        """

        from scipy.interpolate import RegularGridInterpolator

        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        dx, dy = x[1] - x[0], y[1] - y[0]
        field = gaussian_random_field((len(x), len(y)), (dx, dy), corr_func, rng)
        self.values = V0 * _normalized(field, normalize)
        self._x0, self._y0 = x[0], y[0]
        self._Lx, self._Ly = len(x) * dx, len(y) * dy
        # periodic continuation: append the first row and column at the end
        ext = np.pad(self.values, ((0, 1), (0, 1)), mode="wrap")
        self._interp = RegularGridInterpolator((np.append(x, x[0] + self._Lx), np.append(y, y[0] + self._Ly)), ext)

    def V(self, r, t):
        x, y = r
        x = self._x0 + np.mod(np.asarray(x) - self._x0, self._Lx)
        y = self._y0 + np.mod(np.asarray(y) - self._y0, self._Ly)
        return self._interp(np.stack([x, y], axis=-1)) + 0.0j


class BoundaryAbsorber2d(Potential2d):
    r"""Absorbing layer along the edges of a rectangular grid.

    Inside a layer of width $l$ along each edge, the potential is
    $-i\eta\,((l - d)/l)^2$ with $d$ the distance to the edge. The quadratic
    onset keeps reflections small.
    """

    is_time_dependent = False

    def __init__(self, size, width, strength):
        """Create an absorbing boundary layer.

        Parameters
        ----------
        size : tuple
            Grid boundaries ((x_min, x_max), (y_min, y_max)).
        width : float
            Width l of the absorbing layer.
        strength : float
            Maximum absorption rate eta (positive).
        """

        (self._x0, self._x1), (self._y0, self._y1) = size
        self._l, self._eta = float(width), float(strength)

    def V(self, r, t):
        x, y = r
        d = np.minimum.reduce(
            [np.asarray(x) - self._x0, self._x1 - np.asarray(x), np.asarray(y) - self._y0, self._y1 - np.asarray(y)]
        )
        ramp = np.clip((self._l - d) / self._l, 0.0, None)
        return -1j * self._eta * ramp**2
