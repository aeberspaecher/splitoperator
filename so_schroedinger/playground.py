r"""An interactive 2d playground: draw walls, launch wavepackets, watch.

>>> %matplotlib widget          # needs ipympl, also in JupyterLite
>>> pg = Playground2d()
>>> pg.show()

In the figure:

- **drag** with the left mouse button to launch a wavepacket from the press
  point, with a momentum along the drag (longer drag, faster packet),
- **shift-drag** (or drag with the right button) to draw a wall,
- **space** pauses and resumes, **c** clears the walls, **r** removes the wave.

The same can be done from code, which also works without a widget backend:

>>> pg.add_wall((-2, -4), (-2, 4))
>>> pg.launch((-6, 0), (8, 0))
>>> pg.run(200)
>>> pg.draw()
"""

import numpy as np

from .animation import complex_to_rgb
from .grid import Grid2d
from .potentials import Potential2d
from .timeprop import SplitOperator
from .wavepackets import Gaussian2d

__all__ = ["Playground2d"]


class _ArrayPotential(Potential2d):
    """A potential given by an array on the grid, which the playground edits."""

    is_time_dependent = False

    def __init__(self, values):
        self.values = values

    def V(self, r, t):
        return self.values + 0.0j


class Playground2d:
    r"""A 2d box to play with waves: walls are drawn as thick line segments of
    height ``wall_height``, and launched packets are added to the wave.

    Parameters
    ----------
    size : float, optional
        Half width of the square box.
    n : int, optional
        Grid points per direction.
    wall_height : float, optional
        Potential of the walls; packets faster than $\sqrt{2V}$ go over them.
    wall_width : float, optional
        Thickness of the walls.
    packet_width : float, optional
        Width of launched packets.
    momentum_scale : float, optional
        Momentum per unit of drag length.
    dt : float, optional
        Time step.
    steps_per_frame : int, optional
        Time steps between two frames of the animation.
    absorbing : bool, optional
        Absorb the wave at the edges instead of wrapping it around.
    """

    def __init__(
        self,
        size=10.0,
        n=256,
        wall_height=200.0,
        wall_width=0.3,
        packet_width=0.6,
        momentum_scale=1.5,
        dt=0.005,
        steps_per_frame=4,
        absorbing=True,
    ):
        self.size, self.n = float(size), int(n)
        self.wall_height, self.wall_width = float(wall_height), float(wall_width)
        self.packet_width, self.momentum_scale = float(packet_width), float(momentum_scale)
        self.dt, self.steps_per_frame = float(dt), int(steps_per_frame)
        bounds = ((-self.size, self.size), (-self.size, self.size))
        x = np.linspace(-self.size, self.size, self.n, endpoint=False)
        X, Y = np.meshgrid(x, x, indexing="ij")
        self._walls = np.zeros_like(X)
        self._potential = _ArrayPotential(self._walls)
        absorber = None
        if absorbing:
            from .potentials import BoundaryAbsorber2d

            absorber = BoundaryAbsorber2d(bounds, 0.15 * self.size, 20.0)
        self.grid = Grid2d(bounds, self.n, self._potential, Gaussian2d(0.0, 0.0, 1.0), absorber=absorber)
        self.grid.psi = np.zeros_like(self.grid.psi)
        self.propagator = SplitOperator()
        self.paused = False
        self._press = None
        self._fig = self._image = self._animation = self._preview = None
        self._scale = None

    # --- editing from code ---------------------------------------------------

    def add_wall(self, start, end, width=None):
        """Add a wall along the segment from ``start`` to ``end`` (x, y)."""

        width = self.wall_width if width is None else float(width)
        (x0, y0), (x1, y1) = start, end
        X, Y = self.grid.X, self.grid.Y
        dx, dy = x1 - x0, y1 - y0
        length2 = dx**2 + dy**2
        if length2 == 0:
            s = np.zeros_like(X)
        else:
            s = np.clip(((X - x0) * dx + (Y - y0) * dy) / length2, 0.0, 1.0)
        distance = np.hypot(X - x0 - s * dx, Y - y0 - s * dy)
        wall = 0.5 * (1 - np.tanh((distance - width / 2) / (0.25 * width)))
        np.maximum(self._walls, self.wall_height * wall, out=self._walls)
        self._update_potential()

    def clear_walls(self):
        """Remove all walls."""

        self._walls[:] = 0.0
        self._update_potential()

    def clear_wave(self):
        """Remove the wave."""

        self.grid.psi = np.zeros_like(self.grid.psi)

    def launch(self, position, momentum, width=None):
        """Add a Gaussian packet at ``position`` with ``momentum`` (px, py);
        the total wave is renormalized."""

        width = self.packet_width if width is None else float(width)
        packet = Gaussian2d(position[0], position[1], width, width, momentum[0], momentum[1])
        self.grid.psi = self.grid.psi + packet.psi((self.grid.X, self.grid.Y))
        self.grid.renormalize_psi()
        self._scale = 0.6 * float(np.max(np.abs(self.grid.psi)))

    def run(self, n_steps):
        """Propagate by ``n_steps`` time steps."""

        if self.grid.psi_norm > 0:
            self.propagator.propagate(self.grid, self.dt, int(n_steps))
        else:
            self.grid.t += self.dt * int(n_steps)

    def _update_potential(self):
        self.grid.update_potential(self.grid.t)

    # --- drawing ---------------------------------------------------------------

    def _rgb(self):
        psi = self.grid.psi
        # a fixed brightness scale, set at the last launch, so that the wave
        # fades as it spreads and is absorbed
        scale = self._scale if self._scale else np.max(np.abs(psi))
        if scale > 0:
            amplitude = np.abs(psi) / scale
            # brightness ~ sqrt(|psi|), so the spreading wave stays visible
            rgb = complex_to_rgb(np.exp(1j * np.angle(psi)) * np.sqrt(amplitude), vmax=1.0)
        else:
            rgb = np.zeros(psi.shape + (3,))
        walls = (self._walls / self.wall_height)[..., None]
        rgb = rgb * (1 - 0.6 * walls) + 0.6 * walls  # walls in light gray
        return np.transpose(rgb, (1, 0, 2))

    def draw(self, ax=None):
        """Draw the current wave (phase as color, brightness as amplitude) and
        the walls; returns the axes."""

        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(self._rgb(), origin="lower", extent=self.grid.extent, interpolation="bilinear")
        ax.set(xticks=[], yticks=[], title=f"t = {self.grid.t:.2f}")
        return ax

    def show(self, interval=30):
        """Open the interactive figure; needs an interactive backend such as
        ipympl (``%matplotlib widget``). Returns the figure."""

        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        fig, ax = plt.subplots(figsize=(6, 6))
        self._fig, self._ax = fig, ax
        self._image = ax.imshow(self._rgb(), origin="lower", extent=self.grid.extent, interpolation="bilinear")
        (self._preview,) = ax.plot([], [], "w-", lw=1.5)
        ax.set(xticks=[], yticks=[])
        ax.set_title("drag: launch   shift-drag: wall   space: pause   c: clear walls   r: clear wave", fontsize=8)
        fig.canvas.mpl_connect("button_press_event", self._on_press)
        fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        fig.canvas.mpl_connect("button_release_event", self._on_release)
        fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._animation = FuncAnimation(fig, self._frame, interval=interval, cache_frame_data=False, blit=False)
        return fig

    def _frame(self, _):
        if not self.paused:
            self.run(self.steps_per_frame)
        self._image.set_data(self._rgb())
        return (self._image,)

    # --- events ------------------------------------------------------------------

    def _is_wall_gesture(self, event):
        return event.button == 3 or (event.key is not None and "shift" in event.key)

    def _on_press(self, event):
        if event.inaxes is None or event.xdata is None:
            return
        self._press = (event.xdata, event.ydata, self._is_wall_gesture(event))

    def _on_motion(self, event):
        if self._press is None or event.xdata is None or self._preview is None:
            return
        x0, y0, _ = self._press
        self._preview.set_data([x0, event.xdata], [y0, event.ydata])

    def _on_release(self, event):
        if self._press is None:
            return
        x0, y0, wall = self._press
        self._press = None
        if self._preview is not None:
            self._preview.set_data([], [])
        if event.xdata is None:
            return
        x1, y1 = event.xdata, event.ydata
        if wall:
            self.add_wall((x0, y0), (x1, y1))
        else:
            self.launch((x0, y0), (self.momentum_scale * (x1 - x0), self.momentum_scale * (y1 - y0)))

    def _on_key(self, event):
        if event.key == " ":
            self.paused = not self.paused
        elif event.key == "c":
            self.clear_walls()
        elif event.key == "r":
            self.clear_wave()
