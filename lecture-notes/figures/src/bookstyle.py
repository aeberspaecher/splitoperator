"""Common style for the figures of the lecture notes and slides.

Every figure is a vector PDF typeset with LaTeX in the fonts of the book
(Palatino text and maths, Euler e and i), sized to the text block so that
it is included at 100 % and its lettering matches the captions. Images
(colour maps of fields) are embedded as rasters at 600 dpi.
"""

import pathlib

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "pdf"

# Text block of the book: A4, DIV=11, BCOR=8mm (see book.tex).
TEXTWIDTH = 5.78  # inches
FULL = TEXTWIDTH
HALF = 0.49 * TEXTWIDTH

# A small, colour-blind safe palette (Okabe-Ito order, darkened blue first).
BLUE = "#1F4E79"
ORANGE = "#D55E00"
GREEN = "#009E73"
SKY = "#56B4E9"
PURPLE = "#8E5BA8"
YELLOW = "#E69F00"
GREY = "#7F7F7F"
CYCLE = [BLUE, ORANGE, GREEN, PURPLE, SKY, YELLOW, GREY]

PREAMBLE = r"""
\usepackage[T1]{fontenc}
\usepackage{newpxtext}
\usepackage[varbb]{newpxmath}
\usepackage{bm}
\usepackage{siunitx}
\DeclareMathAlphabet\matheuler{U}{eur}{m}{n}
\newcommand{\ee}{\matheuler{e}}
\newcommand{\ii}{\matheuler{i}}
\newcommand{\dd}{\mathrm{d}}
\renewcommand{\vec}[1]{\bm{#1}}
"""


def setup():
    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": PREAMBLE,
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
            "savefig.dpi": 600,
            "figure.dpi": 150,
            "image.interpolation": "none",
            "pdf.fonttype": 42,
        }
    )


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", path)


setup()


# Slides: 16:9 Beamer frames are 16 cm wide; figures for slides only are
# drawn at this width in the slide font size (see slides_preamble.tex).
SLIDEWIDTH = 5.6  # inches


def label(ax, text, x=-0.16, y=1.0):
    """Panel label (a), (b), ... in the upper left corner outside the axes."""
    ax.text(x, y, f"({text})", transform=ax.transAxes, ha="left", va="top")


# --- Helpers for "intuition" figures: phase colouring and space-time carpets.


def phase_rgb(psi, vmax=None, gamma=0.6, background="black"):
    """Domain colouring of a complex field: hue = phase, brightness = |psi|.

    ``gamma`` < 1 lifts faint tails so that interference stays visible;
    ``background`` is the colour of psi = 0 ("black" or "white").
    """
    import numpy as np
    from matplotlib.colors import hsv_to_rgb

    psi = np.asarray(psi)
    a = np.abs(psi)
    vmax = a.max() if vmax is None else vmax
    v = np.clip(a / vmax, 0, 1) ** gamma
    h = (np.angle(psi) / (2 * np.pi)) % 1.0
    if background == "white":
        hsv = np.stack([h, v, np.ones_like(v)], axis=-1)
    else:
        hsv = np.stack([h, np.full_like(v, 0.85), v], axis=-1)
    return hsv_to_rgb(hsv)


def phase_wheel(ax, size=0.16, loc=(0.82, 0.62), background="black"):
    """A small colour wheel legend for phase colouring, inset into ``ax``."""
    import numpy as np

    ins = ax.inset_axes([loc[0], loc[1], size, size * ax.bbox.width / ax.bbox.height])
    u = np.linspace(-1, 1, 101)
    X, Y = np.meshgrid(u, u)
    z = (X + 1j * Y) * (np.abs(X + 1j * Y) <= 1)
    ins.imshow(phase_rgb(z, 1.0, gamma=1.0, background=background), origin="lower", extent=(-1, 1, -1, 1))
    ins.set_axis_off()
    return ins


def carpet(ax, data, extent, cmap="magma", log=None, xlabel="$x$", ylabel="$t$", **kw):
    """Space-time image of a density, time running upwards.

    ``data[i_t, i_x]``; with ``log=vmin`` the colour scale is logarithmic.
    """
    from matplotlib.colors import LogNorm

    norm = LogNorm(vmin=log, vmax=data.max()) if log else None
    im = ax.imshow(data, origin="lower", aspect="auto", extent=extent, cmap=cmap, norm=norm, rasterized=True, **kw)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return im


def evolve(grid, dt, every, n_frames, prop=None, field="density"):
    """Propagate and return frames (``density``, ``psi``) and their times."""
    import numpy as np

    import so_schroedinger as so

    prop = prop or so.SplitOperator()
    frames, times = [], []
    for _ in range(n_frames):
        psi = np.array(grid.psi)
        frames.append(np.abs(psi) ** 2 if field == "density" else psi.copy())
        times.append(grid.t)
        prop.propagate(grid, dt, every)
    return np.array(frames), np.array(times)
