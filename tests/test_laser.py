import numpy as np
import pytest
from scipy.integrate import trapezoid

import so_schroedinger as so
from so_schroedinger import laser, units


@pytest.mark.parametrize("envelope", ["sin2", "trapezoid", "gaussian"])
def test_pulse_field_is_minus_derivative_of_vector_potential(envelope):
    pulse = laser.Pulse(0.05, 0.057, 6, envelope=envelope, cep=0.3, t0=10.0)
    t = np.linspace(0, pulse.t0 + pulse.duration + 50, 200001)
    E_numeric = -np.gradient(pulse.A(t), t)
    inside = (t > pulse.t0 + 1) & (t < pulse.t0 + pulse.duration - 1)
    assert np.max(np.abs(E_numeric - pulse.E(t))[inside]) < 1e-6
    # no field outside the pulse, no DC component
    assert pulse.E(np.array([0.0, pulse.t0 + pulse.duration + 1]))[0] == 0.0
    assert abs(trapezoid(pulse.E(t), t)) < 1e-6
    if envelope != "gaussian":
        assert np.max(np.abs(pulse.E(t))) == pytest.approx(0.05, rel=0.02)


def test_pulse_derived_quantities():
    pulse = laser.Pulse(units.field_from_intensity(1e14), units.omega_from_wavelength(800), 10)
    assert pulse.ponderomotive_energy / units.eV == pytest.approx(5.97, abs=0.05)
    assert pulse.cutoff(0.5) == pytest.approx(0.5 + 3.17 * pulse.ponderomotive_energy)
    assert pulse.keldysh(0.5) == pytest.approx(np.sqrt(0.5 / (2 * pulse.ponderomotive_energy)))
    with pytest.raises(ValueError):
        laser.Pulse(0.05, 0.057, 3, envelope="box")
    with pytest.raises(ValueError):
        laser.Pulse(0.05, 0.057, 3, envelope="trapezoid", ramp=2)


def test_soft_coulomb_ground_state():
    grid = so.Grid1d((-60, 60), 1024, so.SoftCoulomb(), so.Gaussian1d(0, 1, 0))
    assert so.diagonalize(grid, 1, return_states=False)[0] == pytest.approx(-0.5, abs=1e-6)
    V2 = so.SoftCoulomb(Z=2, a=1, center=(1.0, 0.0)).V((np.array([1.0]), np.array([0.0])), 0)
    assert np.real(V2[0]) == pytest.approx(-2.0)


def test_free_electron_follows_vector_potential():
    # a free electron starting at rest ends with p = A(t) - A(0), and the
    # dipole acceleration is the force -E(t)
    pulse = laser.Pulse(0.05, 0.1, 3)
    grid = so.Grid1d((-200, 200), 2048, laser.LaserField(pulse), so.Gaussian1d(0.0, 5.0, 0.0))
    response = laser.DipoleResponse()
    response(grid)
    so.SplitOperator().propagate(grid, 0.05, int(pulse.duration / 2 / 0.05), callback=response, every=10)
    t = response.t
    assert np.allclose(response.velocity, pulse.A(t) - pulse.A(0), atol=1e-6)
    assert np.allclose(response.acceleration, -pulse.E(t), atol=1e-6)
    assert np.allclose(response.population, 1.0)


def test_laser_field_2d_polarization():
    field = laser.LaserField(lambda t: 2.0, polarization=(1.0, 1.0))
    V = field.V((np.array([1.0]), np.array([1.0])), 0.0)
    assert np.real(V[0]) == pytest.approx(2.0 * np.sqrt(2))


def test_harmonic_spectrum_finds_frequency():
    t = np.arange(0, 2000, 0.1)
    order, power = laser.harmonic_spectrum(t, np.cos(3 * 0.05 * t), omega0=0.05)
    assert order[np.argmax(power)] == pytest.approx(3.0, abs=0.02)
    with pytest.raises(ValueError):
        laser.harmonic_spectrum(t**1.1, t)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_photoelectron_spectrum_of_a_bound_state_and_a_free_packet(n):
    from so_schroedinger.laser import photoelectron_spectrum

    grid = so.Grid1d((-200, 200), 2048, so.SoftCoulomb(), so.Gaussian1d(0, 1, 0))
    E0 = so.ground_state(grid)
    E = np.linspace(-0.8, -0.2, 1201)
    P = photoelectron_spectrum(grid, E, width=0.01, n=n)
    assert E[np.argmax(P)] == pytest.approx(E0, abs=1e-3)
    if n > 1:  # the Lorentzian window of n = 1 has long tails
        assert np.trapezoid(P, E) == pytest.approx(1.0, abs=1e-3)

    packet = so.Grid1d((-400, 400), 8192, so.ConstantPotential(0.0), so.Gaussian1d(0, 20, 1.0))
    E = np.linspace(0, 1.2, 601)
    P = photoelectron_spectrum(packet, E, width=0.02, n=max(n, 2))  # wider than the box level spacing
    assert np.trapezoid(P, E) == pytest.approx(1.0, abs=1e-4)
    assert np.trapezoid(E * P, E) == pytest.approx(packet.energy(), abs=1e-4)


def test_photoelectron_spectrum_needs_1d():
    from so_schroedinger.laser import photoelectron_spectrum

    grid = so.Grid2d(((-4, 4), (-4, 4)), 16, so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1))
    with pytest.raises(ValueError):
        photoelectron_spectrum(grid, [0.0], 0.1)
