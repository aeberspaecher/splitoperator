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
