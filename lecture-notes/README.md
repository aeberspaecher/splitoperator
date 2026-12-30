# Quantum Mechanics in Motion

Lecture notes and slides for the 14-week course on quantum dynamics
described in [`docs/course.md`](../docs/course.md), aimed at
advanced undergraduates and beginning graduate students. Chapters 1 to 14
follow the weeks of the course; part V (chapters 15 to 17) goes beyond it,
to semiclassical quantization, chaotic scattering and resonances, and
light in dielectric cavities, with the Helmholtz equation as a
Schrödinger equation. Each chapter
points to the notebooks of its lab, and ends with further reading and
problems. The current builds are [`qm-in-motion.pdf`](qm-in-motion.pdf)
(the notes) and [`slides/pdf/`](slides/pdf/) (one Beamer deck per lecture).

The LaTeX setup follows the optics book *A Guided Tour of Modern Optics*:
KOMA-Script `scrbook`, New PX fonts, the `simple_math` macros, tcolorbox
boxes for computer work and asides, and biblatex with biber.

## Building

Requirements: TeX Live with `latexmk`, `biber`, `beamer` and the `newpx`,
`koma-script`, `biblatex`, `siunitx` and `tcolorbox` packages (on Debian
or Ubuntu: `texlive-latex-extra texlive-fonts-extra texlive-science
texlive-bibtex-extra biber latexmk`), and for the figures Python 3 with
numpy, scipy, matplotlib and this repository's `so_schroedinger` package
(`pip install -e .` in the repository root).

    make            # figures, the notes and all slide decks
    make notes      # only the notes
    make slides     # only the slide decks
    make figures    # only the figures
    make clean

The notes are written to `qm-in-motion.pdf` and the decks to
`slides/pdf/lectureNN.pdf`; LaTeX by-products go to `build/`. Notebook
titles are read from `../notebooks/*.ipynb` by
`scripts/make_notebook_names.py`, so references such as "notebook 21
(An atom in a laser pulse)" stay in step with the notebooks.

## Layout

| Path | Content |
|---|---|
| `book.tex` | main file of the notes: A4, KOMA-Script `scrbook` |
| `tex/preamble.tex` | packages, house style, boxes, problem lists, QM macros |
| `tex/simple_math.sty` | maths macros from [simpleMath](https://github.com/aeberspaecher/simpleMath) |
| `tex/chapters.tex` | parts and the order of chapters |
| `frontmatter/`, `chapters/` | the text, one file per chapter, appendices A to C |
| `bib/qmotion.bib` | the bibliography |
| `figures/src/fig_chNN.py` | one script per chapter figure, computed with `so_schroedinger` where possible |
| `figures/src/bookstyle.py` | common figure style: LaTeX fonts, sizes, colours |
| `figures/pdf/` | the generated figures |
| `slides/slides_preamble.tex` | Beamer theme (16:9) with the fonts, colours and macros of the notes |
| `slides/lectureNN.tex` | one deck per lecture, using the figures of the notes |
