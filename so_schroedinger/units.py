r"""Conversion between SI-like units and the (Hartree) atomic units used by
the package, $\hbar = m_e = e = 4\pi\varepsilon_0 = 1$.

Each constant is the size of a unit in atomic units, so multiplying converts
to atomic units and dividing converts back::

    from so_schroedinger import units

    E = 1.5 * units.eV           # 1.5 eV in Hartree
    x = 2.0 * units.nm           # 2 nm in Bohr radii
    t_fs = grid.t / units.fs     # time on the grid in femtoseconds

The values are CODATA 2018.
"""

import numpy as np

__all__ = [
    "hartree",
    "eV",
    "meV",
    "bohr",
    "angstrom",
    "nm",
    "um",
    "fs",
    "ps",
    "as_",
    "c",
    "alpha",
    "V_per_m",
    "omega_from_wavelength",
    "wavelength_from_omega",
    "field_from_intensity",
    "intensity_from_field",
    "ponderomotive_energy",
]

# energy
hartree = 1.0
eV = 1.0 / 27.211386245988  # 1 eV in Hartree
meV = 1e-3 * eV

# length
bohr = 1.0
angstrom = 1.0 / 0.529177210903  # 1 Angstrom in Bohr radii
nm = 10.0 * angstrom
um = 1e3 * nm

# time
fs = 1.0 / 0.024188843265857  # 1 fs in atomic units of time
ps = 1e3 * fs
as_ = 1e-3 * fs  # attosecond; "as" is a Python keyword

# constants
alpha = 7.2973525693e-3  # fine structure constant
c = 1.0 / alpha  # speed of light

# electric field
V_per_m = 1.0 / 5.14220674763e11  # 1 V/m in atomic units of field strength

_I_AU = 3.50944758e16  # intensity (W/cm^2) of a field with amplitude 1 a.u.


def omega_from_wavelength(wavelength_nm):
    """Photon energy (= angular frequency) in atomic units of light with the
    given vacuum wavelength in nm."""

    return 2 * np.pi * c / (np.asarray(wavelength_nm) * nm)


def wavelength_from_omega(omega):
    """Vacuum wavelength in nm of light with angular frequency ``omega``
    (atomic units)."""

    return 2 * np.pi * c / np.asarray(omega) / nm


def field_from_intensity(intensity_w_cm2):
    r"""Peak field amplitude $E_0$ (atomic units) of linearly polarized light
    with the given cycle-averaged intensity in W/cm²."""

    return np.sqrt(np.asarray(intensity_w_cm2) / _I_AU)


def intensity_from_field(E0):
    """Cycle-averaged intensity in W/cm² of linearly polarized light with peak
    field amplitude ``E0`` (atomic units)."""

    return _I_AU * np.asarray(E0) ** 2


def ponderomotive_energy(E0, omega):
    r"""Ponderomotive energy $U_p = E_0^2 / (4\omega^2)$ in atomic units."""

    return np.asarray(E0) ** 2 / (4.0 * np.asarray(omega) ** 2)
