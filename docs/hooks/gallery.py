"""MkDocs hook: build the notebook gallery page from the executed notebooks.

For each notebook in ``notebooks/`` it takes the title (first heading), the
first paragraph and one figure (the one at index ``metadata["gallery"]["image"]``
of the notebook's images, or the last one) and writes ``docs/gallery.md`` with
a card per notebook, linking to JupyterLite and Colab. The generated files are
not tracked by git.
"""

import base64
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
COLAB = "https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/"
LITE = "../lite/lab/index.html?path="


def _images(nb):
    for cell in nb["cells"]:
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" in data:
                yield data["image/png"]


def _thumbnail(png_b64, path, width=480):
    raw = base64.b64decode(png_b64)
    try:
        from PIL import Image

        image = Image.open(io.BytesIO(raw))
        if image.width > width:
            image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        image.save(path, optimize=True)
    except ImportError:
        path.write_bytes(raw)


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
            body = body[:257].rsplit(" ", 1)[0] + " ..."
        return title.group(1).strip(), body
    return None, ""


def build_gallery():
    thumbs = DOCS / "gallery"
    thumbs.mkdir(exist_ok=True)
    cards = []
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        nb = json.loads(path.read_text(encoding="utf-8"))
        title, body = _summary(nb)
        images = list(_images(nb))
        if title is None:
            continue
        image_html = ""
        if images:
            index = nb.get("metadata", {}).get("gallery", {}).get("image", -1)
            thumb = thumbs / f"{path.stem}.png"
            _thumbnail(images[index], thumb)
            image_html = f'<img src="{thumb.name}" alt="" loading="lazy">'
        number = path.stem.split("_")[0]
        cards.append(
            f'<div class="gallery-card">{image_html}'
            f'<div class="gallery-text"><strong>{number} · {title}</strong>'
            f"<p>{body}</p>"
            f'<p class="gallery-links"><a href="{LITE}{path.name}">Run in the browser</a> · '
            f'<a href="{COLAB}{path.name}">Open in Colab</a></p></div></div>'
        )
    page = (
        "# Notebook gallery\n\n"
        "Every notebook runs in the browser (JupyterLite, nothing to install) or on Colab.\n\n"
        '<div class="gallery">\n' + "\n".join(cards) + "\n</div>\n"
    )
    (DOCS / "gallery.md").write_text(page, encoding="utf-8")


def on_pre_build(config, **kwargs):
    build_gallery()
