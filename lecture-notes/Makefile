# Build the lecture notes "Quantum Mechanics in Motion" and the slides.
#   make          figures (if their scripts changed), the notes and the slides
#   make notes    only the notes
#   make slides   only the slide decks, one per lecture
#   make figures  only the figures
#   make clean    remove LaTeX by-products
PY ?= python3
FIG_SRC := $(wildcard figures/src/fig_*.py)
FIG_STAMP := $(patsubst figures/src/fig_%.py,figures/pdf/.%.stamp,$(FIG_SRC))
DECKS := $(wildcard slides/lecture[0-9][0-9].tex)
DECK_PDF := $(patsubst slides/%.tex,slides/pdf/%.pdf,$(DECKS))
LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error

all: notes slides

notes: qm-in-motion.pdf

slides: $(DECK_PDF)

figures: $(FIG_STAMP)

# A figure script may write several PDFs; a stamp records that it ran.
figures/pdf/.%.stamp: figures/src/fig_%.py figures/src/bookstyle.py
	cd figures/src && $(PY) fig_$*.py
	touch $@

tex/notebooks.tex: scripts/make_notebook_names.py $(wildcard ../notebooks/*.ipynb)
	$(PY) scripts/make_notebook_names.py

qm-in-motion.pdf: book.tex tex/*.tex tex/*.sty frontmatter/*.tex chapters/*.tex bib/*.bib $(FIG_STAMP) tex/notebooks.tex
	mkdir -p build/chapters build/frontmatter
	TEXINPUTS=./tex//: $(LATEXMK) -outdir=build book.tex
	cp build/book.pdf qm-in-motion.pdf

slides/pdf/%.pdf: slides/%.tex slides/slides_preamble.tex tex/notebooks.tex bib/*.bib $(FIG_STAMP)
	mkdir -p slides/pdf build/slides
	TEXINPUTS=./tex//:./slides//: $(LATEXMK) -outdir=build/slides slides/$*.tex
	cp build/slides/$*.pdf $@

clean:
	rm -rf build

.PHONY: all notes slides figures clean
