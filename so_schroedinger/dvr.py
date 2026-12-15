r"""Discrete variable representations (DVR) in one dimension.

A DVR is a basis of functions $\theta_i(x)$, each localized at one of the
points $x_i$ of a quadrature rule: $\theta_i(x_j) = \delta_{ij}/\sqrt{w_i}$.
The potential is then diagonal, $V_{ij} \approx V(x_i)\,\delta_{ij}$ (the
quadrature approximation), and only the kinetic energy is a full matrix,
known in closed form or from a small transformation. Diagonalizing
$H = T + V$ gives the eigenstates on the points; the error falls
exponentially with the number of points once they resolve the wavefunction
(Light, Hamilton and Lill, J. Chem. Phys. **82**, 1400 (1985); Light and
Carrington, Adv. Chem. Phys. **114**, 263 (2000); Tannor, *Introduction to
Quantum Mechanics: A Time-Dependent Perspective*, ch. 11).

- :class:`SincDVR`: equally spaced points on an infinite line, with the
  kinetic matrix of Colbert and Miller, J. Chem. Phys. **96**, 1982 (1992).
- :class:`FourierDVR`: the same points on a periodic interval; its kinetic
  matrix is the FFT kinetic energy of :class:`~so_schroedinger.grid.Grid1d`
  written out as a matrix (the Fourier grid Hamiltonian of Marston and
  Balint-Kurti, J. Chem. Phys. **91**, 3571 (1989)).
- :class:`HermiteDVR`: the Gauss-Hermite points of a harmonic oscillator
  basis, denser in the middle, from the eigenvalues of the position matrix
  (Harris, Engerholm and Gwinn, J. Chem. Phys. **43**, 1515 (1965)).

All use atomic units with $m = 1$. The matrices are dense: up to a few
thousand points.

>>> dvr = so.dvr.SincDVR(0.0, 30.0, 200)
>>> energies, c = dvr.eigenstates(so.MorsePotential1d(20.0, 0.7, 3.0), 5)
>>> psi = dvr.wavefunction(c[0], x)  # on any points x
"""

import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal

__all__ = ["DVR", "SincDVR", "FourierDVR", "HermiteDVR"]


class DVR:
    """Base class: points ``x``, weights ``weights`` and the kinetic matrix
    ``kinetic`` of a DVR; derived classes set them and implement
    :meth:`basis`."""

    x = None
    weights = None
    kinetic = None

    @property
    def n(self):
        """Number of points (basis functions)."""
        return len(self.x)

    def potential_matrix(self, potential, t=0.0):
        """The diagonal of the potential, $V(x_i)$, real part.

        Parameters
        ----------
        potential : Potential or callable
            A :class:`~so_schroedinger.potentials.Potential`, or a function
            ``V(x)``.
        """

        if hasattr(potential, "V"):
            return np.real(np.asarray(potential.V(self.x, t)))
        return np.real(np.asarray(potential(self.x), dtype=complex))

    def hamiltonian(self, potential, t=0.0):
        """The Hamiltonian matrix $T_{ij} + V(x_i)\\,\\delta_{ij}$."""
        return self.kinetic + np.diag(self.potential_matrix(potential, t))

    def eigenstates(self, potential, n_states=None, t=0.0):
        """Eigenvalues and eigenvectors of :meth:`hamiltonian`.

        Returns
        -------
        energies : array
            The lowest ``n_states`` eigenvalues (all by default), ascending.
        coefficients : array
            ``coefficients[k]`` is eigenvector $k$, the coefficients of
            $\\psi_k = \\sum_i c_i\\theta_i$, normalized to
            $\\sum_i |c_i|^2 = 1$.
        """

        n = self.n if n_states is None else min(int(n_states), self.n)
        energies, vectors = eigh(self.hamiltonian(potential, t), subset_by_index=(0, n - 1))
        vectors = vectors * np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(n)])
        return energies, vectors.T

    def values(self, c):
        r"""$\psi(x_i) = c_i/\sqrt{w_i}$, the wavefunction at the points."""
        return np.asarray(c) / np.sqrt(self.weights)

    def basis(self, x):
        r"""The basis functions at the positions ``x``: an array of shape
        ``(len(x), n)`` with $\theta_i(x)$ in column $i$."""
        raise NotImplementedError

    def wavefunction(self, c, x):
        r"""$\psi(x) = \sum_i c_i\,\theta_i(x)$ at the positions ``x``."""
        return self.basis(np.atleast_1d(np.asarray(x, dtype=float))) @ np.asarray(c)


class SincDVR(DVR):
    r"""Equally spaced points with sinc basis functions on an infinite line
    (Colbert and Miller).

    The basis functions are $\theta_i(x) = \mathrm{sinc}((x - x_i)/\Delta
    x)/\sqrt{\Delta x}$, and the kinetic matrix is

    $$T_{ij} = \frac{1}{2\Delta x^2}\begin{cases}\pi^2/3 & i = j,\\
    2(-1)^{i-j}/(i-j)^2 & i \ne j.\end{cases}$$

    The wavefunction is taken to vanish outside the points, as for a hard
    wall just beyond them.

    Parameters
    ----------
    x_min, x_max : float
        First and last point.
    n : int
        Number of points.
    """

    def __init__(self, x_min, x_max, n):
        self.x = np.linspace(float(x_min), float(x_max), int(n))
        self.dx = self.x[1] - self.x[0]
        self.weights = np.full(int(n), self.dx)
        d = np.arange(int(n))[:, None] - np.arange(int(n))[None, :]
        off = 2.0 * (-1.0) ** np.abs(d) / np.where(d == 0, 1, d) ** 2
        self.kinetic = np.where(d == 0, np.pi**2 / 3, off) / (2 * self.dx**2)

    def basis(self, x):
        return np.sinc((x[:, None] - self.x[None, :]) / self.dx) / np.sqrt(self.dx)


class FourierDVR(DVR):
    r"""Equally spaced points on a periodic interval, as on
    :class:`~so_schroedinger.grid.Grid1d`, with the kinetic energy
    $k^2/2$ applied by FFT and written out as a matrix.

    For the same interval and number of points, its eigenvalues are those
    of :func:`~so_schroedinger.eigenstates.diagonalize`; the basis functions
    are the periodic sinc functions (Dirichlet kernels) that interpolate
    with the grid's Fourier components.

    Parameters
    ----------
    x_min, x_max : float
        Interval; ``x_max`` is not a point (periodicity).
    n : int
        Number of points.
    """

    def __init__(self, x_min, x_max, n):
        n = int(n)
        self.x_min, self.length = float(x_min), float(x_max) - float(x_min)
        self.x = np.linspace(float(x_min), float(x_max), n, endpoint=False)
        self.dx = self.length / n
        self.weights = np.full(n, self.dx)
        self.k = 2 * np.pi * np.fft.fftfreq(n, self.dx)
        kinetic = np.fft.ifft(self.k[:, None] ** 2 / 2 * np.fft.fft(np.eye(n), axis=0), axis=0)
        self.kinetic = np.real(kinetic + kinetic.conj().T) / 2

    def basis(self, x):
        n = self.n
        k = self.k.copy()
        if n % 2 == 0:
            k[n // 2] = 0.0  # the Nyquist component enters as a cosine, splitting e^{+-ik_N x} equally
        phases = np.exp(1j * (x[:, None] - self.x_min) * k[None, :])  # (len(x), n)
        if n % 2 == 0:
            phases[:, n // 2] = np.cos(np.pi * n * (x - self.x_min) / self.length)
        # theta_i(x) = sum_k e^{ik(x - x_i)} / (n sqrt(dx))
        shift = np.exp(-1j * np.outer(k, self.x - self.x_min))
        if n % 2 == 0:
            shift[n // 2] = np.cos(np.pi * n * (self.x - self.x_min) / self.length)
        return np.real(phases @ shift) / (n * np.sqrt(self.dx))


def _hermite_functions(n, xi):
    """Harmonic oscillator eigenfunctions phi_0..phi_{n-1} at xi (omega = 1),
    by the stable recursion; shape (n, len(xi))."""

    phi = np.zeros((n, len(xi)))
    phi[0] = np.pi**-0.25 * np.exp(-(xi**2) / 2)
    if n > 1:
        phi[1] = np.sqrt(2.0) * xi * phi[0]
    for k in range(2, n):
        phi[k] = np.sqrt(2.0 / k) * xi * phi[k - 1] - np.sqrt((k - 1) / k) * phi[k - 2]
    return phi


class HermiteDVR(DVR):
    r"""Gauss-Hermite points of the lowest $n$ harmonic oscillator states.

    The points are the eigenvalues of the position matrix $x_{mn}$ in the
    basis of the lowest $n$ eigenstates $\varphi_m$ of the oscillator
    $\omega^2(x - x_0)^2/2$, and the eigenvectors $U$ turn the basis into
    functions $\theta_i = \sum_m U_{mi}\varphi_m$ localized at the points.
    The kinetic matrix is $U^T T U$ with the exact $T$ of the finite
    oscillator basis. The points crowd where the oscillator states live, so
    few of them suffice for a vibration near $x_0$ with frequency close to
    $\omega$.

    Parameters
    ----------
    n : int
        Number of points.
    omega : float, optional
        Frequency of the oscillator basis.
    x0 : float, optional
        Its center.
    """

    def __init__(self, n, omega=1.0, x0=0.0):
        n = int(n)
        self.omega, self.x0 = float(omega), float(x0)
        m = np.arange(n)
        xi = eigh_tridiagonal(np.zeros(n), np.sqrt(m[1:] / 2.0), eigvals_only=True)
        phi = _hermite_functions(n, xi)
        # Gauss quadrature: the weights are 1/sum_m phi_m(x_i)^2, and the eigenvectors of the
        # position matrix are U_mi = phi_m(x_i) sqrt(w_i), here without the rounding of tiny components
        w = 1.0 / np.sum(phi**2, axis=0)
        self._U = phi * np.sqrt(w)
        self.x = self.x0 + xi / np.sqrt(self.omega)
        self.weights = w / np.sqrt(self.omega)
        # p^2/2 in the oscillator basis: (omega/4) [(2m+1) on the diagonal, -sqrt((m+1)(m+2)) two off]
        t_ho = np.diag(self.omega / 4 * (2 * m + 1.0))
        off = -self.omega / 4 * np.sqrt((m[:-2] + 1.0) * (m[:-2] + 2.0))
        t_ho += np.diag(off, 2) + np.diag(off, -2)
        self.kinetic = self._U.T @ t_ho @ self._U

    def basis(self, x):
        xi = np.sqrt(self.omega) * (x - self.x0)
        phi = _hermite_functions(self.n, xi) * self.omega**0.25
        return phi.T @ self._U
