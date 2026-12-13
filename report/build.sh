#!/bin/sh
# regenerate numbers and figures, build, and name the PDF
set -e
cd "$(dirname "$0")"
python3 make_numbers.py
python3 make_figures.py
tectonic main.tex
cp main.pdf IMRT_Final_Report.pdf
