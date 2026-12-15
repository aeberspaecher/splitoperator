r"""Scattering matrices from wavepacket cross-correlations, and collinear
atom-diatom reactions.

**The cross-correlation method.** A wavepacket $\phi_\mathrm{in}$ starts in
an asymptotic region, moving towards the scatterer, and a reference packet
$\chi_\mathrm{out}$ sits in an asymptotic region of the same or another
channel, moving away from it. Both are expanded in the scattering states
$|\psi^+_E\rangle$, and the Fourier transform of their cross-correlation
$C(t) = \langle\chi_\mathrm{out}|e^{-iHt}|\phi_\mathrm{in}\rangle$ picks
out one energy:

$$\int_0^\infty e^{iEt}C(t)\,\mathrm{d}t = 2\pi\,\langle\chi_\mathrm{out}|
\delta(E - H)|\phi_\mathrm{in}\rangle = \frac{2\pi\,S_{\beta\alpha}(E)\,
b_\beta^*(k_\beta)\,a_\alpha(k_\alpha)}{\sqrt{|k_\alpha k_\beta|}},$$

where $a_\alpha(k)$ and $b_\beta(k)$ are the momentum amplitudes of the two
packets along their channel's translational coordinate,
$a(k) = (2\pi)^{-1/2}\int\phi(s)\,e^{-iks}\mathrm{d}s$, at the channel
momenta $k_{\alpha,\beta} = \pm\sqrt{2(E - \varepsilon_{\alpha,\beta})}$
(mass 1). One propagation thus gives the complex S-matrix element,
amplitude and phase, at all energies the two packets contain (Tannor and
Weeks, J. Chem. Phys. **98**, 3884 (1993); Tannor, *Introduction to Quantum
Mechanics: A Time-Dependent Perspective*, sec. 7.2 and ch. 18). The packets
start outside the interaction region, so the Møller operators that turn
asymptotic states into scattering states act on them as free propagation.
:class:`CrossCorrelation` records $C(t)$ and returns $S(E)$.

**Collinear reactions.** For A + BC → AB + C on a line, the mass-scaled
Jacobi coordinates of either arrangement make the kinetic energy that of a
single particle of mass 1 in a plane, so a
:class:`~so_schroedinger.grid.Grid2d` holds the whole reaction.
:class:`CollinearReaction` converts between grid coordinates, Jacobi
coordinates and bond lengths and builds the channel packets;
:class:`LEPSPotential` is the London-Eyring-Polanyi-Sato surface.
"""

import numpy as np

from .analyzers import Analyzer
from .dvr import SincDVR
from .potentials import Potential2d

__all__ = [
    "CrossCorrelation",
    "momentum_amplitude",
    "gaussian_momentum_amplitude",
    "CollinearReaction",
    "LEPSPotential",
    "HYDROGEN_MASS",
]

HYDROGEN_MASS = 1.00782503223 * 1822.888486209  # mass of a hydrogen atom in electron masses


def momentum_amplitude(s, phi, k):
    r"""$a(k) = (2\pi)^{-1/2}\int\phi(s)\,e^{-iks}\,\mathrm{d}s$ of a function
    sampled at equally spaced points ``s``, at the momenta ``k``."""

    s, k = np.asarray(s, dtype=float), np.atleast_1d(np.asarray(k, dtype=float))
    return np.exp(-1j * np.outer(k, s)) @ np.asarray(phi) * (s[1] - s[0]) / np.sqrt(2 * np.pi)


def gaussian_momentum_amplitude(s0, sigma, p0, k):
    r"""Momentum amplitude of the packet ``Gaussian1d(s0, sigma, p0)``,
    $a(k) = (\sigma^2/\pi)^{1/4}\,e^{-\sigma^2(k - p_0)^2/2 - iks_0}$."""

    k = np.asarray(k, dtype=float)
    return (sigma**2 / np.pi) ** 0.25 * np.exp(-(sigma**2) * (k - p0) ** 2 / 2 - 1j * k * s0)


class CrossCorrelation(Analyzer):
    r"""Record the cross-correlations $C_j(t) = \langle\chi_j|\psi(t)\rangle$
    with fixed reference packets $\chi_j$, and compute S-matrix elements
    from them (see the module description).

    Call it at every step from the start, and propagate until every
    $C_j(t)$ has died out; the packets must lie in asymptotic regions, with
    the potential flat along their channel coordinate, and an absorber must
    remove the outgoing waves before they wrap around the grid.

    Parameters
    ----------
    references : array or list of arrays
        The $\chi_j$ on the grid.
    """

    def __init__(self, references):
        refs = references if isinstance(references, (list, tuple)) else [references]
        self._refs = [np.conj(np.asarray(r, dtype=complex)) for r in refs]
        self._t = []
        self._C = []

    def add_data(self, grid):
        psi = np.asarray(grid.psi)
        self._t.append(grid.t)
        self._C.append([np.sum(r * psi) * grid.dV for r in self._refs])

    @property
    def t(self):
        """Sample times."""
        return np.array(self._t)

    @property
    def C(self):
        r"""$C_j(t)$, shape ``(n_times, n_references)``."""
        return np.array(self._C).reshape(len(self._t), len(self._refs))

    def transform(self, E):
        r"""$\int e^{iEt}C_j(t)\,\mathrm{d}t$ over the recorded times (trapezoid
        rule, times counted from the first call), shape ``(len(E),
        n_references)``."""

        E = np.atleast_1d(np.asarray(E, dtype=float))
        t = self.t - self._t[0]
        w = np.gradient(t)
        w[0], w[-1] = (t[1] - t[0]) / 2, (t[-1] - t[-2]) / 2
        return np.exp(1j * np.outer(E, t)) @ (w[:, None] * self.C)

    def smatrix(self, E, a_in, k_in, b_out, k_out, index=0):
        r"""S-matrix elements $S_{\beta\alpha}(E)$ for reference ``index``.

        Parameters
        ----------
        E : array
            Total energies.
        a_in, k_in : array
            Momentum amplitude of the initial packet at the channel momentum
            $k_\alpha(E)$, and that momentum (negative for a packet moving
            towards smaller channel coordinate).
        b_out, k_out : array
            The same for reference packet ``index`` and its channel.

        Returns
        -------
        S : array
            Complex $S_{\beta\alpha}(E)$; NaN where the packets have no
            weight (below $10^{-8}$ of their peak) or a channel is closed.
        """

        a_in, b_out = np.asarray(a_in), np.asarray(b_out)
        k_in, k_out = np.asarray(k_in, dtype=float), np.asarray(k_out, dtype=float)
        weight = np.nan_to_num(np.abs(a_in * b_out))
        ok = (weight > 1e-8 * weight.max()) & np.isfinite(k_in) & np.isfinite(k_out)
        denominator = np.where(ok, 2 * np.pi * np.conj(b_out) * a_in, 1.0)
        s = np.sqrt(np.abs(k_in * k_out)) * self.transform(E)[:, index] / denominator
        return np.where(ok, s, np.nan)

    def projection(self, E, b_out, k_out, index=0):
        r"""Overlaps $\langle\psi^-_{E,\beta}|\phi\rangle$ of the initial
        state with the energy-normalized scattering states that leave in the
        channel of reference ``index``, with incoming boundary conditions.

        This is the photodissociation amplitude (Tannor, ch. 17): with
        $\phi = \mu\,\varphi_i$ the initial state lifted to a dissociative
        surface, $|\langle\psi^-_{E,\beta}|\phi\rangle|^2$ is the partial
        cross section into fragment channel $\beta$, up to the factor
        $\propto\omega$ of the photon energy, and the sum over channels is the
        spectral density $\langle\phi|\delta(E - H)|\phi\rangle$. Only the
        outgoing reference packet is needed: $\phi$ may start anywhere, e.g.
        in the Franck-Condon region,

        $$\langle\psi^-_{E,\beta}|\phi\rangle = \frac{\sqrt{|k_\beta|}}
        {2\pi\,b^*(k_\beta)}\int_0^\infty e^{iEt}\,C(t)\,\mathrm{d}t,$$

        provided that $C(t)$ vanishes for $t < 0$ (the reference only meets
        waves that leave).

        Parameters
        ----------
        E : array
            Energies.
        b_out, k_out : array
            Momentum amplitude of the reference packet at the channel momentum,
            and that momentum.

        Returns
        -------
        amplitude : array
            Complex overlaps; NaN where the reference has no weight or the
            channel is closed.
        """

        b_out = np.asarray(b_out)
        k_out = np.asarray(k_out, dtype=float)
        weight = np.nan_to_num(np.abs(b_out))
        ok = (weight > 1e-8 * weight.max()) & np.isfinite(k_out)
        denominator = np.where(ok, 2 * np.pi * np.conj(b_out), 1.0)
        amplitude = np.sqrt(np.abs(k_out)) * self.transform(E)[:, index] / denominator
        return np.where(ok, amplitude, np.nan)


def _channel_momentum(E, threshold, sign):
    E = np.asarray(E, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.where(E > threshold, sign * np.sqrt(2 * (E - threshold)), np.nan)


class CollinearReaction:
    r"""Geometry of a collinear reaction A + BC → AB + C.

    With $r$ the BC distance and $R$ the distance of A from the center of
    mass of BC, the mass-scaled Jacobi coordinates $x = \sqrt{\mu_{A,BC}}R$,
    $y = \sqrt{\mu_{BC}}\,r$ give the kinetic energy
    $\frac12(p_x^2 + p_y^2)$, that of a particle of mass 1. The product
    arrangement AB + C has its own mass-scaled Jacobi coordinates, related
    to these by a rotation and a reflection; the reactant and product
    valleys meet at the skew angle $\beta$ with
    $\tan\beta = \sqrt{m_B M/(m_A m_C)}$ ($60°$ for three equal masses). The
    grid coordinates $(X, Y)$ are $(x, y)$ rotated such that the two valleys
    open symmetrically about the $+Y$ axis, which wastes the least of a
    rectangular grid.

    Parameters
    ----------
    m_a, m_b, m_c : float
        Masses of the atoms in electron masses (atomic units).
    """

    def __init__(self, m_a, m_b, m_c):
        self.m_a, self.m_b, self.m_c = float(m_a), float(m_b), float(m_c)
        total = self.m_a + self.m_b + self.m_c
        self.mu = {
            "reactant": (self.m_a * (self.m_b + self.m_c) / total, self.m_b * self.m_c / (self.m_b + self.m_c)),
            "product": (self.m_c * (self.m_a + self.m_b) / total, self.m_a * self.m_b / (self.m_a + self.m_b)),
        }
        self.skew_angle = np.arctan(np.sqrt(self.m_b * total / (self.m_a * self.m_c)))
        self.rotation = np.pi / 2 - self.skew_angle / 2

    def _to_reactant_scaled(self, X, Y):
        c, s = np.cos(self.rotation), np.sin(self.rotation)
        return c * X + s * Y, -s * X + c * Y

    def _from_reactant_scaled(self, x, y):
        c, s = np.cos(self.rotation), np.sin(self.rotation)
        return c * x - s * y, s * x + c * y

    def bond_lengths(self, X, Y):
        r"""$r_{AB}$ and $r_{BC}$ at grid points."""

        x, y = self._to_reactant_scaled(np.asarray(X), np.asarray(Y))
        mu_trans, mu_vib = self.mu["reactant"]
        R, r_bc = x / np.sqrt(mu_trans), y / np.sqrt(mu_vib)
        return R - self.m_c / (self.m_b + self.m_c) * r_bc, r_bc

    def jacobi(self, X, Y, channel="reactant"):
        r"""Jacobi coordinates $(R, r)$ of ``channel`` (``"reactant"``: A to
        BC and BC; ``"product"``: C to AB and AB) at grid points."""

        r_ab, r_bc = self.bond_lengths(X, Y)
        if channel == "reactant":
            return r_ab + self.m_c / (self.m_b + self.m_c) * r_bc, r_bc
        return r_bc + self.m_a / (self.m_a + self.m_b) * r_ab, r_ab

    def scaled(self, X, Y, channel="reactant"):
        r"""Mass-scaled channel coordinates $(s, u) = (\sqrt{\mu_R}R,
        \sqrt{\mu_r}r)$ at grid points: $s$ along the valley, $u$ across."""

        R, r = self.jacobi(X, Y, channel)
        mu_trans, mu_vib = self.mu[channel]
        return np.sqrt(mu_trans) * R, np.sqrt(mu_vib) * r

    def to_grid(self, R, r, channel="reactant"):
        r"""Grid coordinates of the Jacobi coordinates $(R, r)$ of ``channel``."""

        R, r = np.asarray(R, dtype=float), np.asarray(r, dtype=float)
        if channel == "reactant":
            r_bc, r_ab = r, R - self.m_c / (self.m_b + self.m_c) * r
        else:
            r_ab, r_bc = r, R - self.m_a / (self.m_a + self.m_b) * r
        mu_trans, mu_vib = self.mu["reactant"]
        r_jacobi = r_ab + self.m_c / (self.m_b + self.m_c) * r_bc
        return self._from_reactant_scaled(np.sqrt(mu_trans) * r_jacobi, np.sqrt(mu_vib) * r_bc)

    def vibrational_states(self, diatomic, n_states, channel="reactant", r_range=(0.4, 6.0), n_points=300):
        r"""Vibrational levels and a function for the states of the
        diatomic of ``channel`` in its mass-scaled coordinate $u$.

        Parameters
        ----------
        diatomic : callable
            Its potential curve $V(r)$, a function of the bond length.
        n_states : int
            Number of states.
        r_range : tuple, optional
            Bond lengths covered by the sinc DVR that finds them.
        n_points : int, optional
            Number of DVR points.

        Returns
        -------
        energies : array
            Levels $\varepsilon_v$.
        state : callable
            ``state(v, u)``: the normalized state $v$ at mass-scaled
            positions $u$ (0 outside ``r_range``).
        """

        mu_vib = self.mu[channel][1]
        u_min, u_max = np.sqrt(mu_vib) * np.array(r_range, dtype=float)
        dvr = SincDVR(u_min, u_max, n_points)
        energies, coefficients = dvr.eigenstates(lambda u: diatomic(u / np.sqrt(mu_vib)), n_states)

        def state(v, u):
            u = np.asarray(u, dtype=float)
            inside = (u > u_min) & (u < u_max)
            values = np.zeros(u.shape)
            values[inside] = dvr.wavefunction(coefficients[v], u[inside])
            return values

        return energies, state

    def channel_packet(self, X, Y, channel, vib_state, s0, sigma, p0):
        r"""A product of a Gaussian in the valley coordinate $s$ and a
        vibrational state in $u$ at grid points, ``Gaussian1d(s0, sigma,
        p0)`` in $s$; ``vib_state(u)`` gives the vibrational state, e.g.
        ``lambda u: state(v, u)`` from :meth:`vibrational_states`.
        Negative ``p0`` moves towards the interaction region."""

        s, u = self.scaled(X, Y, channel)
        gauss = (np.pi * sigma**2) ** -0.25 * np.exp(-((s - s0) ** 2) / (2 * sigma**2) + 1j * p0 * (s - s0))
        return gauss * vib_state(u)

    @staticmethod
    def channel_momentum(E, threshold, sign=1):
        r"""$\pm\sqrt{2(E - \varepsilon)}$, NaN for a closed channel."""
        return _channel_momentum(E, threshold, sign)


class LEPSPotential(Potential2d):
    r"""London-Eyring-Polanyi-Sato surface of a collinear triatomic, on the
    grid of a :class:`CollinearReaction`.

    Each pair $i$ (AB, BC, AC) has the Morse singlet and anti-Morse triplet
    curves

    $$E_1 = D\big(e^{-2\beta(r - r_e)} - 2e^{-\beta(r - r_e)}\big),\qquad
    E_3 = \tfrac D2\big(e^{-2\beta(r - r_e)} + 2e^{-\beta(r - r_e)}\big),$$

    whose Coulomb and exchange parts with the Sato parameter $\Delta$ are
    $Q = \frac12[E_1(1 + \Delta) + E_3(1 - \Delta)]$ and
    $J = \frac12[E_1(1 + \Delta) - E_3(1 - \Delta)]$, and

    $$V = \frac{1}{1 + \Delta}\Big(Q_{AB} + Q_{BC} + Q_{AC} -
    \sqrt{\tfrac12[(J_{AB} - J_{BC})^2 + (J_{BC} - J_{AC})^2 +
    (J_{AC} - J_{AB})^2]}\Big).$$

    With one atom far away, $V$ is the Morse curve of the other two,
    measured from their separated atoms (Sato, J. Chem. Phys. **23**, 592
    (1955); Polanyi and Wong, J. Chem. Phys. **51**, 1439 (1969)). The
    parameters are the same for all pairs here, as for H$_3$. Energies are
    shifted by $+D$, so that the bottom of the asymptotic valleys is at 0,
    and capped at ``v_max`` where the atoms come too close (and outside the
    physical region).

    Parameters
    ----------
    reaction : CollinearReaction
        Coordinates.
    D, beta, r_e : float
        Morse parameters (atomic units).
    sato : float
        Sato parameter $\Delta$.
    v_max : float, optional
        Cap of the potential.
    """

    is_time_dependent = False

    def __init__(self, reaction, D, beta, r_e, sato, v_max=0.3):  # noqa: N803 (D as in the literature)
        self.reaction = reaction
        self.D, self.beta, self.r_e, self.sato = float(D), float(beta), float(r_e), float(sato)
        self.v_max = float(v_max)

    def morse(self, r):
        r"""The diatomic curve $E_1(r) + D$ of one pair."""

        e = np.exp(-self.beta * (np.asarray(r) - self.r_e))
        return self.D * (e**2 - 2 * e) + self.D

    def of_bonds(self, r_ab, r_bc):
        r"""$V$ as a function of the two bond lengths (uncapped, shifted by
        $+D$)."""

        r_ab, r_bc = np.asarray(r_ab, dtype=float), np.asarray(r_bc, dtype=float)
        d = self.sato
        q, j = [], []
        for r in (r_ab, r_bc, r_ab + r_bc):
            e = np.exp(-self.beta * (r - self.r_e))
            e1 = self.D * (e**2 - 2 * e)
            e3 = self.D / 2 * (e**2 + 2 * e)
            q.append((e1 * (1 + d) + e3 * (1 - d)) / 2)
            j.append((e1 * (1 + d) - e3 * (1 - d)) / 2)
        exchange = np.sqrt(((j[0] - j[1]) ** 2 + (j[1] - j[2]) ** 2 + (j[2] - j[0]) ** 2) / 2)
        return (q[0] + q[1] + q[2] - exchange) / (1 + d) + self.D

    def V(self, r, t):
        r_ab, r_bc = self.reaction.bond_lengths(*r)
        with np.errstate(over="ignore", invalid="ignore"):
            v = self.of_bonds(np.maximum(r_ab, 0.05), np.maximum(r_bc, 0.05))
        unphysical = (r_ab <= 0.05) | (r_bc <= 0.05) | ~np.isfinite(v)
        return np.where(unphysical, self.v_max, np.minimum(v, self.v_max)) + 0.0j
