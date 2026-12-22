import numpy as np
import pytest
from scipy.special import ai_zeros

import so_schroedinger as so
from so_schroedinger import wkb


def test_bohr_sommerfeld_is_exact_for_harmonic_morse_and_box():
    assert wkb.bohr_sommerfeld(so.HarmOscPot(1.3), 6, (-20, 20)) == pytest.approx(1.3 * (np.arange(6) + 0.5))
    morse = so.MorsePotential1d(40.0, 0.5)
    assert wkb.bohr_sommerfeld(morse, 10, (-3, 60)) == pytest.approx(morse.levels(10), rel=1e-10)
    box = wkb.bohr_sommerfeld(lambda x: 0 * x, 4, (0, 2.0), walls=(True, True))
    assert box == pytest.approx(0.5 * (np.pi * np.arange(1, 5) / 2.0) ** 2)


def test_maslov_index_of_the_bouncer():
    exact = -ai_zeros(6)[0] / 2 ** (1 / 3)
    right = wkb.bohr_sommerfeld(lambda x: x, 6, (0, 40), walls=(True, False))
    wrong = wkb.bohr_sommerfeld(lambda x: x, 6, (0, 40), walls=(True, False), maslov=2)
    assert np.all(np.abs(right - exact) < 0.015)
    assert np.all(np.abs(wrong - exact) > 0.1)


def test_uniform_state_and_period_in_quartic_well():
    quartic = so.FunctionPotential(lambda x: x**4)
    grid = so.Grid1d((-6, 6), 1024, quartic, so.Gaussian1d(0, 1, 0))
    energies, states = so.diagonalize(grid, 7)
    E = wkb.bohr_sommerfeld(quartic, 7, (-6, 6))
    assert E[6] == pytest.approx(energies[6], rel=2e-3)
    psi = wkb.wkb_state(quartic, E[6], grid.x_vals, (-6, 6))
    assert abs(np.sum(psi * np.real(states[6])) * grid.dx) > 0.9999
    a, b = wkb.turning_points(quartic, 1.0, (-6, 6))
    assert (a, b) == pytest.approx((-1.0, 1.0))
    # T = d/step of the full action 2 int p dx
    step = 1e-4
    slope = (
        wkb.phase_integral(quartic, 1 + step, -((1 + step) ** 0.25), (1 + step) ** 0.25)
        - wkb.phase_integral(quartic, 1 - step, -((1 - step) ** 0.25), (1 - step) ** 0.25)
    ) / (2 * step)
    assert wkb.classical_period(quartic, 1.0, a, b) == pytest.approx(2 * slope, rel=1e-6)


def test_transmission_and_splitting():
    barrier = so.EckartPotential1d(0.0, 20.0, 1.0)
    E = 10.0
    k = np.sqrt(2 * E)
    s = np.sinh(np.pi * k) ** 2
    exact = s / (s + np.cosh(np.pi / 2 * np.sqrt(159)) ** 2)
    assert wkb.transmission(barrier, E, (-15, 15)) == pytest.approx(exact, rel=0.15)
    assert wkb.transmission(barrier, 20.0, (-15, 15)) == pytest.approx(0.5, abs=1e-3)

    double_well = so.FunctionPotential(lambda x: 16 * ((x / 2) ** 2 - 1) ** 2)
    grid = so.Grid1d((-7, 7), 512, double_well, so.Gaussian1d(0, 1, 0))
    exact = so.diagonalize(grid, 2, return_states=False)
    E0 = wkb.bohr_sommerfeld(double_well, 1, (-7, 0))[0]
    split = wkb.tunneling_splitting(double_well, E0, (-7, 7), garg=True)
    assert split == pytest.approx(exact[1] - exact[0], rel=0.03)


def test_bohr_sommerfeld_rejects_a_divided_well():
    # a narrow bump off the center splits the oscillator into two wells above E = 3
    with pytest.raises(ValueError):
        wkb.bohr_sommerfeld(lambda x: x**2 / 2 + 3 * np.exp(-(((x - 2.5) / 0.4) ** 2)), 6, (-9, 9))
