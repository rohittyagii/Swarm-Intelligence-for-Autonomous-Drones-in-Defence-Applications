# =============================================================
#  Makefile   Research Paper Project
#  Targets: pdf | sim | clean | distclean
# =============================================================

PAPER_DIR  := paper
TEX_MAIN   := main
SIM_SCRIPT := src/simulation_runner.py
PYTHON     := python3

.PHONY: all pdf sim clean distclean

all: pdf

# ---- Build PDF ----------------------------------------------
pdf:
	@echo "[PDF] Compiling LaTeX manuscript..."
	cd $(PAPER_DIR) && pdflatex $(TEX_MAIN).tex
	cd $(PAPER_DIR) && bibtex  $(TEX_MAIN)
	cd $(PAPER_DIR) && pdflatex $(TEX_MAIN).tex
	cd $(PAPER_DIR) && pdflatex $(TEX_MAIN).tex
	cd $(PAPER_DIR) && mv $(TEX_MAIN).pdf "Swarm Intelligence for Autonomous Drones in Defence Applications - A Rigorous Analysis and Future Outlook.pdf"
	@echo "[PDF] Done → $(PAPER_DIR)/Swarm Intelligence for Autonomous Drones in Defence Applications - A Rigorous Analysis and Future Outlook.pdf"

# ---- Run simulation -----------------------------------------
sim:
	@echo "[SIM] Running simulation pipeline..."
	$(PYTHON) $(SIM_SCRIPT) $(ARGS)

# ---- Clean auxiliary LaTeX files ----------------------------
clean:
	@echo "[CLEAN] Removing LaTeX auxiliary files..."
	cd $(PAPER_DIR) && rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot

# ---- Full clean (includes PDF) ------------------------------
distclean: clean
	@echo "[DISTCLEAN] Removing generated PDF..."
	cd $(PAPER_DIR) && rm -f $(TEX_MAIN).pdf
