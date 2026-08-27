#!/usr/bin/env bash
# =============================================================
# build.sh   Autonomous LaTeX Compilation State Machine
# Implements: compile → bibtex → compile × 2 → heal loop
# Max heal iterations before abort: 3
# =============================================================

set -euo pipefail

PAPER_DIR="$(cd "$(dirname "$0")" && pwd)"
MAIN="main"
LOG="$PAPER_DIR/$MAIN.log"
MAX_HEALS=3
heal_count=0

# ── Locate pdflatex ──────────────────────────────────────────
PDFLATEX=""
for candidate in \
    /Library/TeX/texbin/pdflatex \
    /usr/local/texlive/*/bin/universal-darwin/pdflatex \
    /usr/local/texlive/*/bin/aarch64-darwin/pdflatex \
    /opt/homebrew/bin/pdflatex \
    pdflatex; do
    if command -v "$candidate" &>/dev/null || [ -x "$candidate" ]; then
        PDFLATEX="$candidate"
        break
    fi
done

if [ -z "$PDFLATEX" ]; then
    echo "[FATAL] pdflatex not found. Install MacTeX: brew install --cask mactex-no-gui"
    exit 127
fi

BIBTEX="$(dirname "$PDFLATEX")/bibtex"
[ -x "$BIBTEX" ] || BIBTEX="bibtex"

echo "================================================================"
echo "  LaTeX Build State Machine"
echo "  Compiler : $PDFLATEX"
echo "  BibTeX   : $BIBTEX"
echo "  Working  : $PAPER_DIR"
echo "================================================================"

compile_pass() {
    echo "[PASS $1] pdflatex -interaction=nonstopmode $MAIN.tex"
    "$PDFLATEX" -interaction=nonstopmode "$MAIN.tex" 2>&1
    return $?
}

run_bibtex() {
    echo "[BIBTEX] bibtex $MAIN"
    "$BIBTEX" "$MAIN" 2>&1
    return $?
}

check_errors() {
    # Returns 0 (no fatal errors) or 1 (fatal error detected)
    grep -qE "^! |Emergency stop|Fatal error" "$LOG" 2>/dev/null && return 1
    return 0
}

full_build() {
    local rc=0
    compile_pass 1 || rc=$?
    run_bibtex   || true    # bibtex non-zero is non-fatal on first pass
    compile_pass 2 || rc=$?
    compile_pass 3 || rc=$?
    check_errors && rc=0 || rc=1
    return $rc
}

cd "$PAPER_DIR"

while true; do
    if full_build; then
        echo ""
        echo "================================================================"
        echo "  BUILD SUCCESSFUL"
        mv "$MAIN.pdf" "Swarm Intelligence for Autonomous Drones in Defence Applications - A Rigorous Analysis and Future Outlook.pdf"
        echo "  Output : $PAPER_DIR/Swarm Intelligence for Autonomous Drones in Defence Applications - A Rigorous Analysis and Future Outlook.pdf"
        echo "  Size   : $(du -h "Swarm Intelligence for Autonomous Drones in Defence Applications - A Rigorous Analysis and Future Outlook.pdf" 2>/dev/null | cut -f1 || echo 'unknown')"
        echo "================================================================"
        exit 0
    else
        heal_count=$((heal_count + 1))
        echo ""
        echo "[HEAL $heal_count/$MAX_HEALS] Build failed. Reading $LOG ..."

        if [ "$heal_count" -ge "$MAX_HEALS" ]; then
            echo "[ABORT] Maximum heal iterations ($MAX_HEALS) reached."
            echo "  Last errors from $LOG:"
            grep -E "^! |Error|Warning.*fatal" "$LOG" | head -20
            exit 1
        fi

        # Extract error context from log
        ERR=$(grep -A3 "^! " "$LOG" 2>/dev/null | head -20 || echo "unknown error")
        echo "  Detected: $ERR"

        # ── Pattern-based auto-healing ──────────────────────────────
        # Heal: undefined control sequence \makecell
        if grep -q "makecell" "$LOG" 2>/dev/null; then
            echo "  [FIX] Adding \\usepackage{makecell}"
            sed -i '' 's/\\usepackage{url}/\\usepackage{url}\n\\usepackage{makecell}/' "$MAIN.tex" 2>/dev/null || true
        fi

        # Heal: missing graphicx
        if grep -q "graphicx" "$LOG" 2>/dev/null; then
            echo "  [FIX] Adding \\usepackage{graphicx}"
            sed -i '' 's/\\documentclass\[conference\]{IEEEtran}/\\documentclass[conference]{IEEEtran}\n\\usepackage{graphicx}/' "$MAIN.tex" 2>/dev/null || true
        fi

        # Heal: missing booktabs (toprule/midrule/bottomrule)
        if grep -qE "toprule|midrule|bottomrule" "$LOG" 2>/dev/null; then
            echo "  [FIX] Adding \\usepackage{booktabs}"
            sed -i '' 's/\\usepackage{array}/\\usepackage{array}\n\\usepackage{booktabs}/' "$MAIN.tex" 2>/dev/null || true
        fi

        # Heal: image file not found – report clearly but cannot auto-fix
        if grep -q "File.*not found\|cannot find" "$LOG" 2>/dev/null; then
            echo "  [WARN] Missing figure file. Ensure figures/*.pdf exist."
        fi

        echo "  Retrying build..."
    fi
done
