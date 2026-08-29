#!/bin/bash
pdflatex -interaction=nonstopmode main_short.tex
bibtex main_short
pdflatex -interaction=nonstopmode main_short.tex
pdflatex -interaction=nonstopmode main_short.tex
