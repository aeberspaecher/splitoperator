r"""Dipolar condensates and quantum droplets: mean-field terms beyond $g|\psi|^2$.

A condensate of magnetic atoms (Cr, Er, Dy) feels, besides the contact
interaction $g|\psi|^2$, the long-range and anisotropic dipole-dipole
interaction. For dipoles along the unit vector $\mathbf e$ it is a
convolution, best done in momentum space:

$$\Phi_\mathrm{dd}(\mathbf r) = \mathcal F^{-1}\Big[g_\mathrm{dd}\Big(\frac{3(\mathbf k\cdot\mathbf e)^2}{k^2}
- 1\Big)\,\tilde\rho(\mathbf k)\Big],$$

with $g_\mathrm{dd} = \varepsilon_\mathrm{dd}\,g$ and $\varepsilon_\mathrm{dd} = a_\mathrm{dd}/a$ the ratio of the
dipolar and the scattering lengths. For $\varepsilon_\mathrm{dd} > 1$ a uniform condensate is unstable in mean field;
the Lee-Huang-Yang (LHY) correction of quantum fluctuations, $\gamma|\psi|^3$, stops the collapse and gives
self-bound *quantum droplets* (Kadau et al., Nature **530**, 194 (2016); Wächtler and Santos, Phys. Rev. A **94**,
043618 (2016)).

The terms here are added to a grid with ``mean_field``:

>>> grid = so.Grid3d(box, 64, trap, psi0, g=g,
...                  mean_field=[DipolarInteraction(eps_dd * g), QuantumFluctuations(gamma)])

The propagator adds their potentials to $g|\psi|^2$ in the exact nonlinear
phase step; ``grid.energy()``, ``grid.chemical_potential()`` and
``so.ground_state`` include them. As for $g$, $\psi$ is normalized to 1, so the
strengths include the number of atoms.
"""

import numpy as np
from scipy.special import erfcx

__all__ = ["MeanFieldTerm", "DipolarInteraction", "QuantumFluctuations", "lhy_coefficient", "dipolar_dispersion"]


class MeanFieldTerm:
    r"""A term $E[\rho]$ of the energy functional of a condensate, with the
    potential $U = \delta E/\delta\rho$ it adds to the Gross-Pitaevskii
    equation. ``rho`` is the density $|\psi|^2$ on the grid."""

    def potential(self, grid, rho):
        raise NotImplementedError

    def energy(self, grid, rho):
        raise NotImplementedError


def _k_vectors(grid):
    if grid.dim == 1:
        return (grid.k_vals,)
    if grid.dim == 2:
        return (grid.kx_vals[:, None], grid.ky_vals[None, :])
    return (grid.kx_vals[:, None, None], grid.ky_vals[None, :, None], grid.kz_vals[None, None, :])


class DipolarInteraction(MeanFieldTerm):
    r"""The dipole-dipole interaction of dipoles along ``axis``.

    In 3d, the Fourier transform is $g_\mathrm{dd}(3\cos^2\theta_k - 1)$,
    with $\theta_k$ the angle between $\mathbf k$ and the dipoles. On a
    periodic grid each atom would also interact with the periodic images of
    the cloud; the spherical cutoff of Ronen, Bortolotti and Bohn
    (Phys. Rev. A **74**, 013623 (2006)) removes them by switching the
    interaction off beyond a distance $R$, which multiplies the transform by
    $1 + 3\cos(Rk)/(Rk)^2 - 3\sin(Rk)/(Rk)^3$. The cloud must be smaller
    than $R$, and the box larger than cloud plus $R$.

    In 2d, the grid describes a quasi-2d condensate in a tight harmonic
    confinement along $z$, with the Gaussian ground state of width
    ``width`` ($\ell_z$) across, and the dipoles along $z$
    (perpendicular to the plane). Integrating over $z$ gives
    (Fischer, Phys. Rev. A **73**, 031602 (2006))

    $$\tilde V_\mathrm{dd}(k) = \frac{g_\mathrm{dd}}{\sqrt{2\pi}\,\ell_z}\Big[2 - 3\sqrt\pi\,q\,e^{q^2}
    \mathrm{erfc}(q)\Big], \qquad q = \frac{k\ell_z}{\sqrt2},$$

    repulsive at small $k$ and attractive at large $k$, which makes the
    roton minimum of the excitation spectrum. The contact interaction of the
    same quasi-2d condensate is $g/(\sqrt{2\pi}\,\ell_z)$: pass it as the
    grid's ``g``.

    Parameters
    ----------
    g_dd : float
        Dipolar strength $g_\mathrm{dd} = \varepsilon_\mathrm{dd}\,g$, in the
        units of $g$ (3d coupling, including the number of atoms).
    axis : int or array, optional
        Direction of the dipoles in 3d: 0, 1, 2 for x, y, z, or a vector.
        In 2d only perpendicular dipoles (the default) are supported.
    cutoff : float or None, optional
        Cutoff radius $R$ in 3d; ``"auto"`` (default) takes half of the
        smallest box length, None switches the cutoff off.
    width : float, optional
        Width $\ell_z$ of the transverse ground state of a quasi-2d grid.
    """

    def __init__(self, g_dd, axis=2, cutoff="auto", width=None):
        self.g_dd = float(g_dd)
        self.axis = axis
        self.cutoff = cutoff
        self.width = width
        self._cache = (None, None)

    def kernel(self, grid):
        """The Fourier transform of the interaction on the grid's k values."""
        if self._cache[0] is grid.k_squared:
            return self._cache[1]
        k2 = np.asarray(grid.k_squared, dtype=float)
        ks = _k_vectors(grid)
        if grid.dim == 3:
            e = np.eye(3)[self.axis] if np.ndim(self.axis) == 0 else np.asarray(self.axis, dtype=float)
            e = e / np.linalg.norm(e)
            ke = sum(e[i] * ks[i] for i in range(3))
            with np.errstate(invalid="ignore", divide="ignore"):
                kernel = self.g_dd * (3 * ke**2 / k2 - 1)
            kernel[k2 == 0] = 0.0
            cutoff = self.cutoff
            if cutoff == "auto":
                cutoff = 0.5 * min(grid.x_extent, grid.y_extent, grid.z_extent)
            if cutoff is not None:
                rk = float(cutoff) * np.sqrt(k2)
                with np.errstate(invalid="ignore", divide="ignore"):
                    factor = 1 + 3 * np.cos(rk) / rk**2 - 3 * np.sin(rk) / rk**3
                factor[rk == 0] = 0.0
                # the series avoids cancellation at small Rk
                small = rk < 1e-2
                factor[small] = rk[small] ** 2 / 10
                kernel = kernel * factor
        elif grid.dim == 2:
            if self.width is None:
                raise ValueError("a quasi-2d dipolar interaction needs the transverse width")
            q = np.sqrt(k2) * self.width / np.sqrt(2)
            kernel = self.g_dd / (np.sqrt(2 * np.pi) * self.width) * (2 - 3 * np.sqrt(np.pi) * q * erfcx(q))
        else:
            raise ValueError("dipolar interactions are implemented for 2d and 3d grids")
        kernel = grid.xp.asarray(kernel)
        self._cache = (grid.k_squared, kernel)
        return kernel

    def potential(self, grid, rho):
        xp = grid.xp
        return xp.fft.ifftn(self.kernel(grid) * xp.fft.fftn(rho)).real

    def energy(self, grid, rho):
        return 0.5 * float(np.sum(self.potential(grid, rho) * rho) * grid.dV)


class QuantumFluctuations(MeanFieldTerm):
    r"""The Lee-Huang-Yang correction $\gamma|\psi|^3$ of quantum
    fluctuations in the local density approximation, with the energy
    $\frac25\gamma\int|\psi|^5\,\mathrm dV$. See :func:`lhy_coefficient`
    for $\gamma$ of a dipolar condensate."""

    def __init__(self, gamma):
        self.gamma = float(gamma)

    def potential(self, grid, rho):
        return self.gamma * rho**1.5

    def energy(self, grid, rho):
        return 0.4 * self.gamma * float(np.sum(rho**2.5) * grid.dV)


def lhy_coefficient(g, eps_dd, n_atoms, scattering_length):
    r"""LHY strength $\gamma$ for a 3d dipolar condensate of ``n_atoms`` with
    $\psi$ normalized to 1:

    $$\gamma = \frac{32}{3\sqrt\pi}\,g\,\sqrt{N a^3}\,
    \Big(1 + \frac32\varepsilon_\mathrm{dd}^2\Big),$$

    where $g = 4\pi N a$ (with $\hbar = m = 1$) and the scattering length
    $a$ in the same length unit as the grid; the factor in brackets is the
    usual approximation of the dipolar enhancement (Lima and Pelster, Phys.
    Rev. A **84**, 041604 (2011))."""

    return 32 / (3 * np.sqrt(np.pi)) * g * np.sqrt(n_atoms * scattering_length**3) * (1 + 1.5 * eps_dd**2)


def dipolar_dispersion(k, density, g, g_dd, width, gamma=0.0):
    r"""Bogoliubov dispersion of a uniform quasi-2d dipolar condensate with
    dipoles perpendicular to the plane,

    $$\omega(k) = \sqrt{\frac{k^2}{2}\Big(\frac{k^2}{2} + 2n\tilde V(k) + 3\gamma_2 n^{3/2}\Big)},$$

    with the areal density $n$ (``density``, $1/\text{area}$ for $\psi$
    normalized to 1 on a uniform grid), the 3d couplings ``g`` and ``g_dd``,
    the transverse width $\ell_z$ and an optional 2d LHY strength
    $\gamma_2$ (the ``gamma`` of a :class:`QuantumFluctuations` term on the
    2d grid). Imaginary values are unstable modes: their growth rate is the
    imaginary part."""

    k = np.asarray(k, dtype=float)
    q = k * width / np.sqrt(2)
    v = (g + g_dd * (2 - 3 * np.sqrt(np.pi) * q * erfcx(q))) / (np.sqrt(2 * np.pi) * width)
    eps = k**2 / 2
    return np.sqrt(eps * (eps + 2 * density * v + 3 * gamma * density**1.5) + 0j)
