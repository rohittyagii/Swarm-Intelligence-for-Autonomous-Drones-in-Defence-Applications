"""
extract_docx.py
---------------
Reads a .docx manuscript, extracts all paragraph text and table data,
and writes a clean UTF-8 encoded plain-text file.

Usage:
    python src/extract_docx.py [--input <path>] [--output <path>]
"""

import argparse
import sys
from pathlib import Path

try:
    from docx import Document
except ImportError:
    sys.exit("[ERROR] python-docx is not installed. Run: pip install python-docx")

DEFAULT_INPUT  = Path("paper/raw_manuscript/Swarm Intelligence for Autonomous Drones in Defense Base.docx")
DEFAULT_OUTPUT = Path("paper/raw_manuscript/extracted_text.txt")


def extract_paragraphs(doc):
    return [p.text.strip() for p in doc.paragraphs if p.text.strip()]


def extract_tables(doc):
    blocks = []
    for t_idx, table in enumerate(doc.tables, start=1):
        blocks.append(f"[TABLE {t_idx}]")
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            blocks.append(" | ".join(cells))
        blocks.append("")
    return blocks


def main():
    parser = argparse.ArgumentParser(description="Extract text from a .docx manuscript.")
    parser.add_argument("--input",  type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.input.exists():
        sys.exit(f"[ERROR] Input file not found: {args.input}")

    print(f"[INFO] Loading  : {args.input}")
    doc = Document(str(args.input))

    lines = []

    paras = extract_paragraphs(doc)
    lines.append("=" * 70)
    lines.append("PARAGRAPHS")
    lines.append("=" * 70)
    lines.extend(paras)
    lines.append("")

    tables = extract_tables(doc)
    if tables:
        lines.append("=" * 70)
        lines.append("TABLES")
        lines.append("=" * 70)
        lines.extend(tables)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines)
    args.output.write_text(content, encoding="utf-8")

    print(f"[INFO] Extracted: {len(paras)} paragraphs, {len(doc.tables)} table(s)")
    print(f"[INFO] Written  : {args.output}  ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
