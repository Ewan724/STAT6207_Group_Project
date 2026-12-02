#!/usr/bin/env python3
"""Convert the 10-minute markdown script into a styled Word document."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "AI_CV_Matching_10min_Script.md"
OUT = ROOT / "AI_CV_Matching_10min_Script.docx"

NAVY = RGBColor(0x0B, 0x1F, 0x33)
INK = RGBColor(0x16, 0x32, 0x4F)
TEAL = RGBColor(0x17, 0x7E, 0x89)
CORAL = RGBColor(0xD1, 0x49, 0x5B)
GRAY = RGBColor(0x5B, 0x6B, 0x7B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def shade(cell, hex_fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def add_runs(paragraph, text: str, size: float | None = None, color: RGBColor | None = None):
    """Add text with **bold** and `code` spans."""
    tokens = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for token in tokens:
        if not token:
            continue
        bold = token.startswith("**") and token.endswith("**")
        code = token.startswith("`") and token.endswith("`")
        clean = token[2:-2] if bold else token[1:-1] if code else token
        run = paragraph.add_run(clean)
        run.bold = bold or code
        run.font.name = "Calibri"
        if size:
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = color


def add_table(doc, rows: list[list[str]]):
    if not rows:
        return
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            add_runs(p, value, size=8.5, color=WHITE if r == 0 else INK)
            if r == 0:
                shade(cell, "0B1F33")
                for run in p.runs:
                    run.bold = True
            elif r % 2 == 0:
                shade(cell, "F3F6F9")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def main():
    md = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()

    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    style.font.color.rgb = INK
    style.paragraph_format.space_after = Pt(4)
    style.paragraph_format.line_spacing = 1.08

    for level in (1, 2, 3):
        h = doc.styles[f"Heading {level}"]
        h.font.name = "Calibri"
        h.font.color.rgb = NAVY if level < 3 else TEAL
        h.font.bold = True
        h.font.size = Pt({1: 20, 2: 14, 3: 12}[level])
        h.paragraph_format.space_before = Pt(12 if level == 1 else 8)
        h.paragraph_format.space_after = Pt(4)

    # footer
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("STAT6207 · AI CV Matching · 10-minute script")
    run.font.size = Pt(8)
    run.font.color.rgb = GRAY

    i = 0
    while i < len(md):
        line = md[i].rstrip()
        if not line.strip() or line.strip() == "---":
            i += 1
            continue

        # table block
        if line.lstrip().startswith("|"):
            rows = []
            while i < len(md) and md[i].lstrip().startswith("|"):
                raw = md[i].strip().strip("|")
                cells = [c.strip() for c in raw.split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            add_table(doc, rows)
            continue

        if line.startswith("# "):
            p = doc.add_paragraph(style="Heading 1")
            add_runs(p, line[2:].strip(), size=20, color=NAVY)
        elif line.startswith("## "):
            p = doc.add_paragraph(style="Heading 2")
            add_runs(p, line[3:].strip(), size=14, color=NAVY)
        elif line.startswith("### "):
            p = doc.add_paragraph(style="Heading 3")
            add_runs(p, line[4:].strip(), size=12, color=TEAL)
        elif line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.right_indent = Inches(0.25)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(6)
            add_runs(p, line[2:].strip(), size=10, color=GRAY)
            for r in p.runs:
                r.italic = True
        elif line.startswith("- [ ] "):
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, "☐  " + line[6:].strip(), size=10.5)
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, line[2:].strip(), size=10.5)
        elif re.match(r"^\d+\.\s", line):
            p = doc.add_paragraph(style="List Number")
            add_runs(p, re.sub(r"^\d+\.\s", "", line), size=10.5)
        else:
            p = doc.add_paragraph()
            add_runs(p, line.strip(), size=10.5)

        i += 1

    # Title block at the top: move first heading to a styled title-ish paragraph
    # (The markdown's first heading is already a Heading 1; leave it.)

    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
