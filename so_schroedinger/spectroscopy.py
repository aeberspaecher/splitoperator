r"""Electronic spectra from wavepacket correlation functions.

In the time-dependent picture of spectroscopy (Heller, Acc. Chem. Res.
**14**, 368 (1981); Lee and Heller, J. Chem. Phys. **71**, 4777 (1979);
Tannor, *Introduction to Quantum Mechanics: A Time-Dependent Perspective*,
chs. 13 and 14), a weak light field lifts the initial vibrational state
$\varphi_i$ (energy $E_i$) of one electronic state onto another potential
surface as $\phi = \mu\varphi_i$, with the transition dipole $\mu$ (often
taken constant: the Condon approximation). There it moves under the excited
state Hamiltonian $H_e$, and the spectra are Fourier transforms of overlaps:

- the absorption cross section from the autocorrelation
  $C(t) = \langle\phi|e^{-iH_et}|\phi\rangle$,

  $$\sigma(\omega) \propto \omega\,\mathrm{Re}\int_0^\infty
  e^{i(\omega + E_i)t}\,C(t)\,\mathrm{d}t;$$

- the resonance Raman amplitude to the final vibrational state
  $\varphi_f$ (energy $E_f$) of the lower surface from the cross-correlation
  $C_f(t) = \langle\mu\varphi_f|e^{-iH_et}|\phi\rangle$,

  $$\alpha_{f\leftarrow i}(\omega) = i\int_0^\infty e^{i(\omega + E_i)t}\,
  C_f(t)\,\mathrm{d}t,\qquad \sigma_{f\leftarrow i}(\omega) \propto
  \omega\,\omega_s^3\,|\alpha_{f\leftarrow i}(\omega)|^2,$$

  with the scattered frequency $\omega_s = \omega - (E_f - E_i)$;
- emission (fluorescence) spectra in the same way, with the roles of the
  two surfaces exchanged.

A damping $e^{-\Gamma t}$ stands for the lifetime of the excited state and
for the dephasing by the environment; it gives each line a Lorentzian
width $\Gamma$ (half width at half maximum), and it lets the integrals end
at a finite time. Correlations are recorded during a propagation with
:class:`~so_schroedinger.analyzers.AutoCorrelation` or
:class:`~so_schroedinger.scattering.CrossCorrelation`. Energies are in the
units of the Hamiltonian (atomic units), and the cross sections are given
up to constant factors.
"""

import numpy as np

__all__ = ["line_shape", "absorption_spectrum", "raman_amplitude", "raman_cross_section"]


def _transform(t, C, energies, damping):
    t = np.asarray(t, dtype=float) - float(np.asarray(t)[0])
    C = np.asarray(C)
    energies = np.atleast_1d(np.asarray(energies, dtype=float))
    w = np.gradient(t)
    w[0], w[-1] = (t[1] - t[0]) / 2, (t[-1] - t[-2]) / 2
    return np.exp(1j * np.outer(energies, t)) @ (w * np.exp(-damping * t) * C)


def line_shape(t, C, energies, damping=0.0):
    r"""Spectral density $\frac1\pi\mathrm{Re}\int_0^T e^{iEt - \Gamma t}C(t)\,
    \mathrm{d}t$, which tends to $\langle\phi|\delta(E - H)|\phi\rangle$
    for $\Gamma \to 0$, $T \to \infty$; a sum of Lorentzians of half width
    $\Gamma$ at the eigenenergies, weighted by $|\langle n|\phi\rangle|^2$.

    Parameters
    ----------
    t : array
        Sample times, starting at the moment $\phi$ is prepared
        (trapezoid rule; need not be equidistant).
    C : array
        $C(t)$ at the sample times.
    energies : array
        Energies $E$.
    damping : float, optional
        $\Gamma$. Use one large enough that $e^{-\Gamma T}$ is small, or
        the cut at $T$ adds ripples of width $\pi/T$.
    """

    return np.real(_transform(t, C, energies, damping)) / np.pi


def absorption_spectrum(t, C, omega, E_initial, damping=0.0):  # noqa: N803
    r"""Absorption cross section $\sigma(\omega) \propto \omega\,\pi\,
    \mathrm{line\_shape}(\omega + E_i)$ at the photon energies ``omega``
    (see the module description), normalized such that its integral over
    $\omega$ is $\approx\langle\omega\rangle\langle\phi|\phi\rangle$."""

    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    return omega * line_shape(t, C, omega + E_initial, damping)


def raman_amplitude(t, C_f, omega, E_initial, damping):  # noqa: N803
    r"""Resonance Raman amplitude $\alpha_{f\leftarrow i}(\omega) =
    i\int_0^T e^{i(\omega + E_i)t - \Gamma t}C_f(t)\,\mathrm{d}t$ from the
    cross-correlation $C_f(t)$ (see the module description)."""

    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    return 1j * _transform(t, C_f, omega + E_initial, damping)


def raman_cross_section(t, C_f, omega, E_initial, E_final, damping):  # noqa: N803
    r"""Resonance Raman cross section $\omega\,\omega_s^3\,|\alpha_{f\leftarrow i}
    (\omega)|^2$ (excitation profile), with $\omega_s = \omega - (E_f - E_i)$."""

    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    omega_s = omega - (E_final - E_initial)
    return omega * omega_s**3 * np.abs(raman_amplitude(t, C_f, omega, E_initial, damping)) ** 2
