"""Check the teaching template of the example notebooks and their API links."""

import importlib
import json
import re
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).parent.parent / "notebooks").glob("*.ipynb"))
API = "https://aeberspaecher.github.io/splitoperator/api/generated/"
LINK = re.compile(re.escape(API) + r"([\w.]+)\.html(?:#([\w.]+))?")

# Notebooks that follow the teaching template: a header with learning goals,
# prerequisites, course week and the API used, then exercises and a summary.
TEACHING = {
    "01",
    "02",
    "03",
    "04",
    "05",
    "06",
    "07",
    "08",
    "09",
    "11",
    "12",
    "13",
    "14",
    "16",
    "19",
    "20",
    "28",
    "29",
    "30",
}


def _markdown(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        for cell in nb["cells"]
        if cell["cell_type"] == "markdown"
    ]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_api_links_resolve(path):
    for text in _markdown(path):
        for module_name, anchor in LINK.findall(text):
            module = importlib.import_module(module_name)
            if anchor:
                assert anchor.startswith(module_name + "."), anchor
                obj = module
                for part in anchor[len(module_name) + 1 :].split("."):
                    obj = getattr(obj, part)
                assert getattr(obj, "__module__", module_name) == module_name, (
                    f"{anchor} is documented in {obj.__module__}, not {module_name}"
                )


@pytest.mark.parametrize("path", [p for p in NOTEBOOKS if p.stem[:2] in TEACHING], ids=lambda p: p.stem)
def test_teaching_template(path):
    cells = _markdown(path)
    assert cells[0].startswith("# "), "the first cell holds the title and the intro paragraph"
    header = cells[1]
    for field in ("**Learning goals**", "**Prerequisites:**", "**Course:**", "**API used:**"):
        assert field in header, f"header lacks {field}"
    assert LINK.search(header), "the header links the API it uses"
    headings = [line for text in cells for line in text.splitlines() if line.startswith("## ")]
    assert "## Exercises" in headings
    assert headings[-1] == "## Summary"
    exercises = next(text for text in cells if text.startswith("## Exercises"))
    assert "<details><summary>Solution" in exercises
