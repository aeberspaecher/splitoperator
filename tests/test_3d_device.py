import types

import numpy as np
import pytest

import so_schroedinger as so


def test_3d_oscillator_shells_and_dynamics():
    grid = so.Grid3d(((-8, 8),) * 3, 40, so.HarmOscPot3d(1.0), so.Gaussian3d((0, 0, 0), 1.0))
    assert np.allclose(so.diagonalize(grid, 4, return_states=False), [1.5, 2.5, 2.5, 2.5], atol=1e-8)
    moving = so.Grid3d(((-8, 8),) * 3, 40, so.HarmOscPot3d(1.0), so.Gaussian3d((1.0, 0, 0), 1.0, (0, 0.5, 0)))
    obs = so.analyzers.Observables()
    obs(moving)
    so.SplitOperator().propagate(moving, 0.01, 157, callback=obs, every=157)  # a quarter period
    x, y, z = obs.position[-1]
    assert (x, y, z) == (pytest.approx(0.0, abs=2e-3), pytest.approx(0.5, abs=2e-3), pytest.approx(0.0, abs=1e-8))
    assert obs.energy[-1] == pytest.approx(obs.energy[0], rel=1e-5)
    assert moving.width_r()[2] == pytest.approx(np.sqrt(0.5), rel=1e-4)


def test_3d_save_load_and_soft_coulomb(tmp_path):
    grid = so.Grid3d(((-6, 6),) * 3, 24, so.SoftCoulomb(a=1.0, center=(0.5, 0.0, 0.0)), so.Gaussian3d((0, 0, 0), 1.0))
    assert np.real(grid.V).min() < -0.9
    grid.save_state(tmp_path / "s.npz")
    other = so.Grid3d(((-6, 6),) * 3, 24, so.SoftCoulomb(a=1.0), so.Gaussian3d((1, 0, 0), 1.0))
    other.load_state(tmp_path / "s.npz")
    assert np.allclose(other.psi, grid.psi)


def _fake_module():
    """A stand-in for cupy built on NumPy, to exercise the device code path."""
    return types.SimpleNamespace(asarray=np.asarray, exp=np.exp, abs=np.abs, sum=np.sum, sqrt=np.sqrt, fft=np.fft)


def test_device_path_gives_the_same_result():
    def make():
        return so.Grid1d((-10, 10), 256, so.HarmOscPot(1.0) + so.SoftCoulomb(), so.Gaussian1d(-2, 1, 0.5), g=1.0)

    host, device = make(), make().to_device(_fake_module())
    for grid in (host, device):
        so.SplitOperator().propagate(grid, 0.01, 100)
    assert device.psi_norm == pytest.approx(1.0)
    device.to_host()
    assert device.xp is np
    assert np.allclose(device.psi, host.psi, atol=1e-12)
    rotating = so.Grid2d(((-5, 5), (-5, 5)), 32, so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1), rotation=0.5)
    rotating.to_device(_fake_module())
    with pytest.raises(NotImplementedError):
        so.SplitOperator().propagate(rotating, 0.01, 1)
