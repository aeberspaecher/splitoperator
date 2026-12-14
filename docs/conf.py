"""Sphinx configuration for the so_schroedinger documentation.

Build with

    pip install -e ".[docs]"
    sphinx-build -b html docs docs/_build/html

The notebooks are rendered with their stored outputs (they are not executed
during the build). They live in notebooks/ at the top of the repository and
are copied into docs/notebooks/ on every build; docs/_ext/examples.py writes
the examples page with a card for each of them.
"""

import re
import shutil
import sys
from pathlib import Path

DOCS = Path(__file__).parent
ROOT = DOCS.parent
sys.path.insert(0, str(DOCS / "_ext"))

# Sphinx only reads sources below docs/, so copy the notebooks in.
_nb_target = DOCS / "notebooks"
shutil.rmtree(_nb_target, ignore_errors=True)
shutil.copytree(ROOT / "notebooks", _nb_target, ignore=shutil.ignore_patterns(".ipynb_checkpoints"))

import so_schroedinger  # noqa: E402

project = "so_schroedinger"
author = "Alexander Eberspächer"
copyright = "2026, Alexander Eberspächer"
release = so_schroedinger.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "numpydoc",
    "myst_nb",
    "sphinx_copybutton",
    "examples",
]

exclude_patterns = ["_build", "**.ipynb_checkpoints"]
templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["examples.css"]

# `name` in docstrings links to the Python object of that name.
default_role = "py:obj"

# API reference: one page per module, generated from api/index.rst.
autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_member_order = "bysource"
numpydoc_show_class_members = False
numpydoc_xref_param_type = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}

# Notebooks and Markdown pages.
nb_execution_mode = "off"
myst_enable_extensions = ["dollarmath", "amsmath"]
myst_heading_anchors = 3
# README.md is included below the page title; links into the repository
# (notebooks/, examples/) are not documentation pages.
suppress_warnings = ["myst.header", "myst.xref_missing"]

html_theme = "furo"
html_title = f"so_schroedinger {release}"
html_theme_options = {
    "source_repository": "https://github.com/aeberspaecher/splitoperator",
    "source_branch": "main",
    "source_directory": "docs/",
}


# The docstrings write math as $...$ and $$...$$ (Markdown style). Turn it
# into the :math: role and the math directive before numpydoc parses them.
_DISPLAY = re.compile(r"^(?P<indent>[ \t]*)\$\$(?P<body>.+?)\$\$(?P<tail>[.,;:]?)[ \t]*$", re.S | re.M)
_INLINE = re.compile(r"(?<![\\$])\$(?!\$)(?P<body>[^$\n]+(?:\n[^$\n]+)*?)(?<![\\ ])\$(?!\$)")


def _display(match):
    indent = match.group("indent")
    body = " ".join(line.strip() for line in match.group("body").strip().splitlines())
    return f"\n{indent}.. math::\n\n{indent}   {body}\n\n"


def _inline(match):
    text = match.string
    before = "\\ " if match.start() > 0 and (text[match.start() - 1].isalnum()) else ""
    after = "\\ " if match.end() < len(text) and (text[match.end()].isalnum()) else ""
    body = re.sub(r"\s*\n\s*", " ", match.group("body"))
    return f"{before}:math:`{body}`{after}"


def _dollar_math(app, what, name, obj, options, lines):
    text = "\n".join(lines)
    if "$" not in text:
        return
    text = _DISPLAY.sub(_display, text)
    text = _INLINE.sub(_inline, text)
    lines[:] = text.split("\n")


def setup(app):
    # numpydoc connects with the default priority 500: run before it.
    app.connect("autodoc-process-docstring", _dollar_math, priority=400)
