"""Clean institutional Word (.docx) exporter for Markdown diligence packs and evaluation reports."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt, RGBColor

_BOLD_SPLIT_RE = re.compile(r"(\*\*[^*]+\*\*)")
_BLACK = RGBColor(0x00, 0x00, 0x00)


def _add_formatted_runs(paragraph, text: str, font_name: str = "Calibri", size_pt: int = 11) -> None:
    """Render inline **bold** segments in pure black institutional styling."""
    for part in _BOLD_SPLIT_RE.split(text):
        if not part:
            continue
        is_bold = part.startswith("**") and part.endswith("**") and len(part) > 4
        content = part[2:-2] if is_bold else part
        content = content.replace("`", "")
        run = paragraph.add_run(content)
        run.bold = is_bold
        run.font.name = font_name
        run.font.size = Pt(size_pt)
        run.font.color.rgb = _BLACK


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c)


def _flush_table(doc: Document, table_lines: list[str]) -> None:
    rows: list[list[str]] = []
    for raw in table_lines:
        if _is_table_separator(raw):
            continue
        cells = [c.strip() for c in raw.strip().strip("|").split("|")]
        if any(cells):
            rows.append(cells)
    if not rows:
        return
    num_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=num_cols)
    table.style = "Table Grid"
    for r_idx, row in enumerate(rows):
        for c_idx in range(num_cols):
            val = row[c_idx] if c_idx < len(row) else ""
            cell = table.cell(r_idx, c_idx)
            p = cell.paragraphs[0]
            p.text = ""
            run = p.add_run(val.replace("**", "").replace("`", ""))
            run.bold = r_idx == 0
            run.font.name = "Calibri"
            run.font.size = Pt(9)
            run.font.color.rgb = _BLACK
    doc.add_paragraph("")


def export_markdown_to_docx(markdown_text: str, output_path: Path | str) -> Path:
    """Convert a Markdown research/diligence report into a clean pure-black ``.docx`` file."""
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = _BLACK

    lines = markdown_text.splitlines()
    table_buf: list[str] = []

    def flush_if_needed() -> None:
        if table_buf:
            _flush_table(doc, table_buf)
            table_buf.clear()

    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            table_buf.append(raw)
            continue
        flush_if_needed()

        if not stripped or stripped == "---":
            continue

        if stripped.startswith("# "):
            p = doc.add_heading(level=1)
            run = p.add_run(stripped[2:].strip())
            run.font.name = "Calibri"
            run.font.size = Pt(18)
            run.font.color.rgb = _BLACK
        elif stripped.startswith("## "):
            p = doc.add_heading(level=2)
            run = p.add_run(stripped[3:].strip())
            run.font.name = "Calibri"
            run.font.size = Pt(14)
            run.font.color.rgb = _BLACK
        elif stripped.startswith("### "):
            p = doc.add_heading(level=3)
            run = p.add_run(stripped[4:].strip())
            run.font.name = "Calibri"
            run.font.size = Pt(12)
            run.font.color.rgb = _BLACK
        elif stripped.startswith(("- ", "* ")):
            p = doc.add_paragraph(style="List Bullet")
            _add_formatted_runs(p, stripped[2:].strip(), size_pt=10)
        elif stripped.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            _add_formatted_runs(p, stripped[2:].strip(), size_pt=10)
        else:
            p = doc.add_paragraph()
            _add_formatted_runs(p, stripped, size_pt=11)

    flush_if_needed()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out
