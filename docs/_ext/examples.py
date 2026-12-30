"""Sphinx extension: write the examples page from the notebooks.

For each notebook in ``notebooks/`` it takes the title (first heading), the
first paragraph and one figure (the one at index ``metadata["gallery"]["image"]``
of the notebook's images, or the last one) and writes ``docs/examples.md``
with a card per notebook, grouped by topic. Each card links to the rendered
notebook, to JupyterLite and to Colab. The generated files are not tracked
by git.
"""

import base64
import html
import io
import json
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parent
COLAB = "https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/"
LITE = "lite/lab/index.html?path="

# (title, description, notebook numbers)
GROUPS = [
    (
        "First steps",
        "Free motion, tunneling, bound states and molecular wave packets, a wave that becomes a picture, with the "
        "tools used throughout: phase space pictures, Bohmian trajectories, semiclassical wave packets and WKB, "
        "absorbing boundaries, and how the split operator compares with other propagators, basis sets and "
        "approximations.",
        ["01", "02", "03", "45", "06", "63", "11", "36", "48", "50", "54", "12", "43", "51"],
    ),
    (
        "One dimension",
        "Transmission and scattering times, lattices, gravity, double wells, driven systems and Floquet states, "
        "squeezing, Fermi acceleration and spin echo, time-dependent perturbation theory, electronic spectra, "
        "optimal control, atom optics, the Thouless pump, and light beams in waveguides and fibres.",
        ["14", "44", "15", "16", "17", "09", "28", "52", "42", "30", "10", "46", "07", "31", "32", "37"],
    ),
    (
        "Two dimensions and billiards",
        "Waves in random potentials, behind slits and in cavities of any shape, how classical chaos shows "
        "in eigenstates and spectra, coherent backscattering, a chemical reaction and a molecule breaking apart.",
        ["04", "08", "05", "19", "20", "13", "34", "49", "53"],
    ),
    (
        "Chaos, periodic orbits and resonances",
        "Beyond the grid: the resonances of three disks from the wave-matching determinant and the fractal "
        "Weyl law, periodic orbits in spectra through Gutzwiller's trace formula, the Ehrenfest time in the "
        "quantum standard map, light in a dielectric microcavity from the boundary element method and in a movie "
        "with its rays, and nonlinear eigenvalue problems by contour integrals.",
        ["55", "56", "58", "59", "62", "60"],
    ),
    (
        "Interacting particles",
        "Two particles in one dimension, the mean field of a Bose–Einstein condensate, condensate mixtures, and "
        "dipolar condensates with quantum droplets.",
        ["18", "22", "39", "41", "57"],
    ),
    (
        "Fields and internal states",
        "Atoms in laser pulses, spin and level crossings, adiabatic following and the Berry phase, magnetic "
        "fields, rotating frames, quantum Hall edge states, fields switched on in time, photoelectron spectra, "
        "spin–orbit coupling and the Dirac equation, Dirac cones of a honeycomb lattice, and Rydberg atoms in "
        "electric fields.",
        ["21", "38", "23", "40", "47", "29", "24", "33", "35"],
    ),
    (
        "Open systems, three dimensions and play",
        "Measurement and decoherence, friction and temperature in phase space, 3D grids and GPUs, and an "
        "interactive sandbox.",
        ["25", "61", "26", "27"],
    ),
]

INTRO = """# Examples

The example notebooks are shown here with their stored outputs. Every one of
them also runs in the browser ([JupyterLite](lite/lab/index.html), nothing to
install) or on Colab: use the links on its card.
"""


def _images(nb):
    for cell in nb["cells"]:
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" in data:
                yield data["image/png"]


def _thumbnail(png_b64, stem, size=(1080, 608)):
    """Write the card picture for a figure and return its file name.

    The figure is shrunk to fit `size`, the 16:9 card picture at about three
    device pixels per CSS pixel, so it stays sharp on phones and high-DPI
    screens; its aspect ratio is kept, as the card shows the whole figure.
    WebP keeps the files at about a quarter of the PNG size."""
    raw = base64.b64decode(png_b64)
    try:
        from PIL import Image
    except ImportError:
        path = stem.with_suffix(".png")
        path.write_bytes(raw)
        return path.name
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    image.thumbnail(size, Image.LANCZOS)
    path = stem.with_suffix(".webp")
    image.save(path, quality=90, method=6)
    return path.name


def _summary(nb):
    for cell in nb["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        title = re.search(r"^#\s+(.+)$", text, re.M)
        if not title:
            continue
        body = text[title.end() :].strip().split("\n\n")[0]
        body = re.sub(r"\s+", " ", body)
        if len(body) > 260:
            body = body[:257].rsplit(" ", 1)[0]
            if body.count("$") % 2:  # do not cut a formula in half
                body = body[: body.rindex("$")].rstrip()
            body += " ..."
        return title.group(1).strip(), body
    return None, ""


def _markdown(text):
    """The bits of Markdown used in the summaries, as HTML: math, code, emphasis."""
    parts = re.split(r"(\$[^$]+\$|`[^`]+`)", text)
    out = []
    for part in parts:
        if part.startswith("$") and len(part) > 1:
            out.append(f'<span class="math notranslate nohighlight">\\({html.escape(part[1:-1])}\\)</span>')
        elif part.startswith("`") and len(part) > 1:
            out.append(f"<code>{html.escape(part[1:-1])}</code>")
        else:
            part = html.escape(part)
            part = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", part)
            part = re.sub(r"\*(.+?)\*", r"<em>\1</em>", part)
            part = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1", part)
            out.append(part)
    return "".join(out)


def _card(path, thumbs):
    nb = json.loads(path.read_text(encoding="utf-8"))
    title, body = _summary(nb)
    images = list(_images(nb))
    page = f"notebooks/{path.stem}.html"
    image_html = ""
    if images:
        index = nb.get("metadata", {}).get("gallery", {}).get("image", -1)
        thumb = _thumbnail(images[index], thumbs / path.stem)
        image_html = f'<a href="{page}"><img src="_static/gallery/{thumb}" alt="" loading="lazy"></a>'
    number = path.stem.split("_")[0]
    return (
        f'<div class="gallery-card">{image_html}'
        f'<div class="gallery-text"><a class="gallery-title" href="{page}">{number} · {_markdown(title)}</a>'
        f"<p>{_markdown(body)}</p>"
        f'<p class="gallery-links"><a href="{LITE}{path.name}">Run in the browser</a> · '
        f'<a href="{COLAB}{path.name}">Open in Colab</a></p></div></div>'
    )


def build_examples(app=None):
    thumbs = DOCS / "_static" / "gallery"
    thumbs.mkdir(parents=True, exist_ok=True)
    notebooks = {p.stem.split("_")[0]: p for p in sorted((ROOT / "notebooks").glob("*.ipynb"))}
    missing = sorted(set(notebooks) - {n for _, _, numbers in GROUPS for n in numbers})
    groups = GROUPS + ([("More", "", missing)] if missing else [])
    parts = [INTRO]
    for title, description, numbers in groups:
        paths = [notebooks[n] for n in numbers if n in notebooks]
        cards = "\n".join(_card(p, thumbs) for p in paths)
        toctree = "\n".join(f"notebooks/{p.stem}" for p in paths)
        parts.append(
            f"## {title}\n\n{description}\n\n"
            f'```{{raw}} html\n<div class="gallery">\n{cards}\n</div>\n```\n\n'
            f"```{{toctree}}\n:hidden:\n:caption: {title}\n\n{toctree}\n```\n"
        )
    (DOCS / "examples.md").write_text("\n".join(parts), encoding="utf-8")


def _load_mathjax(app, pagename, templatename, context, doctree):
    # the math in the cards is raw HTML, which Sphinx does not count as math
    if pagename == "examples":
        context["has_maths_elements"] = True


def setup(app):
    app.connect("builder-inited", build_examples)
    app.connect("html-page-context", _load_mathjax, priority=400)
    return {"parallel_read_safe": True}
