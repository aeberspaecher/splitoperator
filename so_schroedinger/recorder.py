"""Record the wavefunction during time propagation, save it to a file and
load it again, e.g. to analyze or animate a long run later."""

import numpy as np

from .analyzers import Analyzer
from .grid import _check_geometry

__all__ = ["Recorder"]


class Recorder(Analyzer):
    r"""Record $\psi(t)$ each time it is called with a grid.

    Use it as a callback like any analyzer, save it with :meth:`save` and get
    it back with :meth:`Recorder.load`. :meth:`restore` puts a recorded state
    back into a grid, so a run can be continued from any frame.

    >>> rec = Recorder()
    >>> prop.propagate(grid, dt, n_steps, callback=rec, every=50)
    >>> rec.save("run.npz")
    >>> rec = Recorder.load("run.npz")
    >>> rec.t, rec.frames.shape

    Parameters
    ----------
    stride : int, optional
        Keep only every ``stride``-th sample in each direction of space, which
        makes long recordings smaller.
    dtype : numpy dtype, optional
        Precision of the stored frames; defaults to the grid's.
    """

    def __init__(self, stride=1, dtype=None):
        self.stride = int(stride)
        self.dtype = dtype
        self._t = []
        self._frames = []
        self._geometry = None

    def add_data(self, grid):
        geo = grid._geometry()
        if self._geometry is None:
            self._geometry = dict(geo, dim=grid.dim)
        elif geo["samples"] != self._geometry["samples"]:
            raise ValueError("all frames must come from grids of the same shape")
        sl = (..., *(slice(None, None, self.stride),) * grid.dim)  # not the axis of components
        self._frames.append(np.array(grid.psi[sl], dtype=self.dtype or grid.dtype))
        self._t.append(grid.t)

    def __len__(self):
        return len(self._t)

    @property
    def t(self):
        """Sample times."""
        return np.array(self._t)

    @property
    def frames(self):
        r"""Recorded wavefunctions, shape ``(n_frames, ...)``."""
        return np.array(self._frames)

    def save(self, file):
        """Save the recording to a NumPy ``.npz`` file (compressed).

        Parameters
        ----------
        file : str, path or file object
            Where to save; ``.npz`` is appended to a file name without it.
        """

        if self._geometry is None:
            raise ValueError("nothing recorded yet")
        np.savez_compressed(
            file,
            t=self.t,
            frames=self.frames,
            stride=self.stride,
            **{k: np.asarray(v) for k, v in self._geometry.items()},
        )

    @classmethod
    def load(cls, file):
        """Load a recording saved with :meth:`save`."""

        rec = cls()
        with np.load(file) as data:
            rec.stride = int(data["stride"])
            rec._t = list(data["t"])
            rec._frames = list(data["frames"])
            rec.dtype = rec._frames[0].dtype if rec._frames else None
            rec._geometry = {
                "dim": int(data["dim"]),
                "lower": list(data["lower"]),
                "extent": list(data["extent"]),
                "samples": [int(n) for n in data["samples"]],
            }
        return rec

    def restore(self, grid, index=-1):
        """Put frame ``index`` and its time into ``grid``, e.g. to continue a
        run from there. Needs ``stride=1`` and a grid of the recorded shape."""

        if self.stride != 1:
            raise ValueError("only recordings with stride=1 can be restored")
        _check_geometry(grid, self._geometry)
        grid.psi = self._frames[index]
        grid.t = float(self._t[index])
        if grid.update_pot:
            grid.update_potential(grid.t)
