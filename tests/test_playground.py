import numpy as np

import so_schroedinger as so


class _Event:
    def __init__(self, x, y, button=1, key=None):
        self.xdata, self.ydata, self.button, self.key, self.inaxes = x, y, button, key, True


def test_playground_walls_reflect_and_launch():
    pg = so.playground.Playground2d(size=8.0, n=128)
    pg.add_wall((0, -8), (0, 8))
    assert pg.grid.V.real.max() > 0.9 * pg.wall_height
    pg.launch((-4, 0), (4, 0))
    assert abs(pg.grid.psi_norm - 1) < 1e-12
    pg.run(300)  # t = 1.5: the packet has hit the wall and turned around
    rho = pg.grid.density
    assert np.sum(rho[pg.grid.X > 0.5]) < 1e-3 * np.sum(rho)
    assert pg.grid.expectation_p()[0] < 0


def test_playground_mouse_and_keys():
    pg = so.playground.Playground2d(size=8.0, n=64)
    pg._on_press(_Event(-2, 3, key="shift"))
    pg._on_release(_Event(2, 3))
    assert pg._walls.max() > 0
    pg._on_press(_Event(-4, -4))
    pg._on_release(_Event(-2, -4))  # launch along +x
    assert pg.grid.expectation_p()[0] > 0
    pg._on_key(_Event(0, 0, key=" "))
    assert pg.paused
    pg._on_key(_Event(0, 0, key="c"))
    assert pg._walls.max() == 0
    pg._on_key(_Event(0, 0, key="r"))
    assert pg.grid.psi_norm == 0
    pg.run(5)  # no wave: only the time advances
    draw = pg.draw()
    assert draw.get_title().startswith("t = ")
