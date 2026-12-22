"""Initial wavepackets for time propagation.

Wavepackets are evaluated through ``psi(x)``, where ``x`` may be a scalar or a
NumPy array of positions.
"""

import logging

import numpy as np

__all__ = [
    "WavePacket",
    "WavepacketSuperposition",
    "Gaussian1d",
    "Gaussian1dEnergy",
    "CoherentState",
    "AiryPacket1d",
    "Gaussian2d",
    "Gaussian3d",
]

log = logging.getLogger(__name__)


class WavePacket:
    """Base class for initial wavepackets.

    Derived classes implement ``psi(r)``, which must accept array-valued
    positions.
    """

    def psi(self, r):
        raise NotImplementedError("Do not call this in the base class!")

    def __add__(self, other):
        return WavepacketSuperposition([self, other])


class WavepacketSuperposition(WavePacket):
    """Create a superposition of several wave packets."""

    def __init__(self, psis):
        """Create a superposition of several wavepackets.

        Parameters
        ----------
        psis : list
            List of WavePacket objects to be added.
        """

        self._psis = list(psis)

    def psi(self, r):
        return sum(p.psi(r) for p in self._psis) + 0.0j


class Gaussian1d(WavePacket):
    """A Gaussian wavepacket in one dimension created from momentum and
    position space width.
    """

    def __init__(self, x0, sigma, p0):
        r"""Create a Gaussian wavepacket
        $\psi(x) = N \exp(-(x-x_0)^2/(2\sigma^2) + i p_0 (x-x_0))$.

        Parameters
        ----------
        x0 : float
            Center position.
        sigma : float
            Position space width.
        p0 : float
            Momentum of corresponding classical particle.
        """

        self.x0 = float(x0)
        self.sigma = float(sigma)
        self.p0 = float(p0)
        log.info("Created a Gaussian wavepacket with kinetic energy of T = p_0^2/2 = %s", self.p0**2 / 2)

    @property
    def sigma(self):
        r"""Width $\sigma$ of $\psi$; the standard deviation of $|\psi|^2$ is
        $\sigma/\sqrt2$."""
        return self._sigma

    @sigma.setter
    def sigma(self, value):
        self._sigma = float(value)
        self.N = np.sqrt(1.0 / (np.sqrt(np.pi) * self._sigma))

    def psi(self, x):
        x = np.asarray(x)
        return self.N * np.exp(-((x - self.x0) ** 2) / (2.0 * self._sigma**2) + 1j * self.p0 * (x - self.x0))


class Gaussian1dEnergy(Gaussian1d):
    """A Gaussian wavepacket in one dimension created from energy parameters."""

    def __init__(self, x0, E0, delta_E, direction=+1):
        """Create a Gaussian wavepacket from energy parameters.

        Parameters
        ----------
        x0 : float
            Center position.
        E0 : float
            Center energy.
        delta_E : float
            Full width half maximum of the Gaussian in energy space. Using
            this and E0, sigma_x will be derived.
        direction : float
            Positive for propagation to the right, negative for propagation to
            the left.

        Notes
        -----
        The narrower the Gaussian in energy space (~ momentum space), the
        broader the Gaussian will be in position space. However, choosing a
        broad energy distribution will lead to high dispersion.

        Journal reference for formulas:
        Hussain and Roberts, Phys. Rev. A 63, 012703 (2000)
        """

        E0, delta_E = float(E0), float(delta_E)
        sigma = 2 * np.sqrt(2 * np.log(2) * E0) / delta_E
        p0 = np.sign(direction) * np.sqrt(2 * E0)
        super().__init__(x0, sigma, p0)
        log.info("Created a Gaussian wavepacket with energy E = %s, FWHM delta_E = %s", E0, delta_E)


class CoherentState(Gaussian1d):
    """A Gaussian wavepacket that does not spread in harmonic potentials."""

    def __init__(self, x0, omega, p0):
        r"""Create a coherent state for an oscillator of frequency $\omega$. The
        momentum can also be specified.

        Parameters
        ----------
        x0 : float
            Center position.
        omega : float
            Harmonic oscillator frequency (as in $V=\omega^2 x^2 / 2$).
        p0 : float
            Momentum of corresponding classical particle.
        """

        super().__init__(x0, np.sqrt(1 / float(omega)), p0)
        log.info("Created a coherent state for omega = %s", float(omega))


class AiryPacket1d(WavePacket):
    r"""An Airy wavepacket, $\psi(x) \propto \mathrm{Ai}((x - x_0)/s)\,
    e^{a (x - x_0)/s}$.

    Without the cutoff, $a = 0$, the Airy function solves the free
    Schrödinger equation without spreading: its shape moves along the
    parabola $x_0 + t^2/(4 s^3)$, although no force acts (Berry and Balazs,
    Am. J. Phys. 47, 264 (1979)). A small $a > 0$ makes it normalizable;
    the packet then keeps its shape for a time of order $s^2/a$.
    """

    def __init__(self, x0, s, a=0.05, p0=0.0):
        r"""Create an Airy wavepacket.

        Parameters
        ----------
        x0 : float
            Position of the zero of the argument; the main lobe sits just to
            its left at $x_0 - 1.02\,s$ and the tail extends to the left.
        s : float
            Length scale.
        a : float, optional
            Exponential cutoff of the tail, > 0.
        p0 : float, optional
            Mean momentum, multiplied in as $e^{i p_0 x}$.
        """

        if a <= 0:
            raise ValueError("the cutoff a must be positive")
        self.x0, self.s, self.a, self.p0 = float(x0), float(s), float(a), float(p0)
        # norm of Ai(x) exp(a x): int Ai^2 e^{2ax} dx = exp(2a^3/3) / sqrt(8 pi a)
        self.N = 1.0 / np.sqrt(self.s * np.exp(2 * self.a**3 / 3) / np.sqrt(8 * np.pi * self.a))

    def psi(self, x):
        from scipy.special import airy

        u = (np.asarray(x) - self.x0) / self.s
        # the exponential decay of Ai on the right is lost in the cutoff factor far out, so clip
        u_c = np.minimum(u, 60.0)
        return self.N * airy(u_c)[0] * np.exp(self.a * u_c) * np.exp(1j * self.p0 * np.asarray(x)) * (u < 60.0)


class Gaussian2d(WavePacket):
    """A Gaussian wavepacket in two dimensions, evaluated as ``psi((X, Y))``."""

    def __init__(self, x0, y0, sigma_x, sigma_y=None, px=0.0, py=0.0):
        r"""Create a 2d Gaussian wavepacket, the product of two 1d Gaussians
        $\psi = \psi_x(x)\,\psi_y(y)$.

        Parameters
        ----------
        x0, y0 : float
            Center position.
        sigma_x, sigma_y : float
            Position space widths; sigma_y defaults to sigma_x.
        px, py : float, optional
            Center momentum.
        """

        self.gx = Gaussian1d(x0, sigma_x, px)
        self.gy = Gaussian1d(y0, sigma_x if sigma_y is None else sigma_y, py)

    def psi(self, r):
        x, y = r
        return self.gx.psi(x) * self.gy.psi(y)


class Gaussian3d(WavePacket):
    """A Gaussian wavepacket in three dimensions, evaluated as ``psi((X, Y, Z))``."""

    def __init__(self, r0, sigma, p0=(0.0, 0.0, 0.0)):
        r"""Create a 3d Gaussian wavepacket, the product of three 1d Gaussians.

        Parameters
        ----------
        r0 : tuple of float
            Center position $(x_0, y_0, z_0)$.
        sigma : float or tuple of float
            Position space widths, one for all directions or one for each.
        p0 : tuple of float, optional
            Center momentum.
        """

        sigmas = np.broadcast_to(np.asarray(sigma, dtype=float), (3,))
        self.factors = [Gaussian1d(c, s, p) for c, s, p in zip(r0, sigmas, p0, strict=True)]

    def psi(self, r):
        x, y, z = r
        return self.factors[0].psi(x) * self.factors[1].psi(y) * self.factors[2].psi(z)
