# Common tasks. Targets marked (data) need the CORT dataset (see README, "Data").
PY ?= python3

.PHONY: help install test lint demo check-report report verify figures inspect

help:
	@echo "make install   install dependencies"
	@echo "make test      run the test suite (no data needed; CORT tests skip without it)"
	@echo "make lint      static checks"
	@echo "make demo      whole method on the synthetic phantom, ~40 s -> results/demo/"
	@echo "make check-report  every number in the final report vs the saved results"
	@echo "make report    build report/main.pdf (needs LaTeX: latexmk + pdflatex)"
	@echo "make inspect   (data) check the CORT files"
	@echo "make verify    (data) re-verify every saved plan on the full grid, ~5 min"
	@echo "make figures   (data) final figures and comparison table, ~3 min"

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check --select F src scripts tests

demo:
	$(PY) scripts/demo.py

check-report:
	$(PY) scripts/check_report.py

report:
	cd report && latexmk -pdf -interaction=nonstopmode main.tex

inspect:
	$(PY) scripts/00_inspect_data.py

verify:
	$(PY) scripts/05_verify_all.py

figures:
	$(PY) scripts/08_final_figures.py
