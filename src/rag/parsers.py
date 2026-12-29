"""Multi-format document parsers with section/page/slide/sheet provenance."""

from __future__ import annotations

import csv
import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.rag.taxonomy import classify_document
from src.schemas import DocumentMetadata, ParsedSegment

logging.getLogger("pypdf").setLevel(logging.ERROR)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".docx", ".md", ".txt", ".pptx", ".xlsx", ".xls", ".csv"}
)

_DATE_RE = re.compile(r"(?:^|\n)\s*(?:date|published|updated)\s*:\s*(\d{4}-\d{2}-\d{2})", re.I)
_FNAME_FULL_DATE_RE = re.compile(r"(20\d{2})[-._]?(0[1-9]|1[0-2])[-._]?(0[1-9]|[12]\d|3[01])")
_FNAME_SHORT_DATE_RE = re.compile(r"(?<!\d)(2[0-9]|3[0-5])(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)")
_MD_HEADER_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract_source_date(text: str, filename: str, mtime: float) -> str:
    match = _DATE_RE.search(text[:1200])
    if match:
        return match.group(1)
    fm = _FNAME_FULL_DATE_RE.search(filename)
    if fm:
        return f"{fm.group(1)}-{fm.group(2)}-{fm.group(3)}"
    sm = _FNAME_SHORT_DATE_RE.search(filename)
    if sm:
        return f"20{sm.group(1)}-{sm.group(2)}-{sm.group(3)}"
    return datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%d")


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return cleaned[:48] or "doc"


def make_doc_id(project_id: str, relative_path: str) -> str:
    """Generate a stable, path-independent document ID."""
    stem = _slugify(Path(relative_path).stem)
    short_hash = hashlib.sha1(f"{project_id}/{relative_path}".encode()).hexdigest()[:6]
    return f"{stem}_{short_hash}"


def _parse_markdown(path: Path) -> list[ParsedSegment]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    segments: list[ParsedSegment] = []
    current_heading = "Overview"
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            segments.append(
                ParsedSegment(
                    text=body,
                    page_or_section=f"Section: {current_heading}",
                    metadata={"heading": current_heading},
                )
            )
        buffer.clear()

    for line in raw.splitlines():
        m = _MD_HEADER_RE.match(line)
        if m:
            flush()
            current_heading = m.group(2).strip()
            buffer.append(current_heading)
        else:
            buffer.append(line)
    flush()
    return segments


def _parse_txt(path: Path) -> list[ParsedSegment]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
    if not blocks:
        return []
    segments: list[ParsedSegment] = []
    buffer: list[str] = []
    start_idx = 1
    current_len = 0

    for idx, block in enumerate(blocks, start=1):
        if buffer and current_len + len(block) > 680:
            label = f"Block {start_idx}" if start_idx == idx - 1 else f"Blocks {start_idx}-{idx - 1}"
            segments.append(ParsedSegment(text="\n\n".join(buffer), page_or_section=label))
            buffer = [block]
            start_idx = idx
            current_len = len(block)
        else:
            buffer.append(block)
            current_len += len(block)

    if buffer:
        end_idx = len(blocks)
        label = f"Block {start_idx}" if start_idx == end_idx else f"Blocks {start_idx}-{end_idx}"
        segments.append(ParsedSegment(text="\n\n".join(buffer), page_or_section=label))
    return segments


def _parse_pdf(path: Path) -> tuple[list[ParsedSegment], int]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    page_count = len(reader.pages)
    segments: list[ParsedSegment] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            segments.append(
                ParsedSegment(
                    text=text,
                    page_or_section=f"Page {page_num}",
                    metadata={"page_number": page_num},
                )
            )
    return segments, page_count


def _parse_docx(path: Path) -> list[ParsedSegment]:
    from docx import Document

    doc = Document(str(path))
    segments: list[ParsedSegment] = []
    current_heading = "Body"
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            segments.append(
                ParsedSegment(
                    text=body,
                    page_or_section=f"Section: {current_heading}",
                    metadata={"heading": current_heading},
                )
            )
        buffer.clear()

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name if para.style else "").lower()
        if style_name.startswith("heading") or style_name == "title":
            flush()
            current_heading = text[:80]
            buffer.append(text)
        else:
            buffer.append(text)
    flush()

    for t_idx, table in enumerate(doc.tables, start=1):
        rows: list[str] = []
        headers = [cell.text.strip().replace("\n", " ") for cell in table.rows[0].cells] if table.rows else []
        for r_idx, row in enumerate(table.rows):
            vals = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if r_idx == 0:
                rows.append(" | ".join(vals))
            elif headers and len(headers) == len(vals):
                pairs = [f"{h}={v}" for h, v in zip(headers, vals, strict=False) if v]
                rows.append("; ".join(pairs))
            else:
                rows.append(" | ".join(vals))
        table_text = "\n".join(rows).strip()
        if table_text:
            segments.append(
                ParsedSegment(
                    text=table_text,
                    page_or_section=f"Table {t_idx}",
                    metadata={"table_index": t_idx},
                )
            )
    return segments


def _parse_pptx(path: Path) -> list[ParsedSegment]:
    from pptx import Presentation

    prs = Presentation(str(path))
    segments: list[ParsedSegment] = []
    for s_idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        title = ""
        if slide.shapes.title and slide.shapes.title.text:
            title = slide.shapes.title.text.strip()
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = "\n".join(p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip())
                if txt:
                    parts.append(txt)
            if shape.has_table:
                tbl = shape.table
                for row in tbl.rows:
                    vals = [c.text.strip().replace("\n", " ") for c in row.cells]
                    if any(vals):
                        parts.append(" | ".join(vals))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Notes: {notes}")
        body = "\n".join(parts).strip()
        if body:
            label = f"Slide {s_idx}: {title[:60]}" if title else f"Slide {s_idx}"
            segments.append(
                ParsedSegment(
                    text=body,
                    page_or_section=label,
                    metadata={"slide_number": s_idx, "title": title},
                )
            )
    return segments


def _detect_header_index(cleaned_rows: list[list[str]], scan_limit: int = 6) -> int:
    """Skip leading single-cell title banners common in financial models and datapacks."""
    best_idx = 0
    for idx, row in enumerate(cleaned_rows[:scan_limit]):
        non_empty = sum(1 for cell in row if cell)
        if non_empty >= 2:
            return idx
    return best_idx


def _rows_to_segments(sheet_name: str, rows: list[list[str]], chunk_rows: int = 20) -> list[ParsedSegment]:
    cleaned_rows = [[str(c).strip() if c is not None else "" for c in r] for r in rows]
    cleaned_rows = [r for r in cleaned_rows if any(r)]
    if not cleaned_rows:
        return []
    header_idx = _detect_header_index(cleaned_rows)
    preamble = [" ".join(c for c in r if c) for r in cleaned_rows[:header_idx]]
    headers = cleaned_rows[header_idx]
    data_rows = cleaned_rows[header_idx + 1 :]
    if not data_rows:
        text = "\n".join([*preamble, " | ".join(h for h in headers if h)]).strip()
        return [ParsedSegment(text=text, page_or_section=f"Sheet: {sheet_name}")]

    segments: list[ParsedSegment] = []
    for start in range(0, len(data_rows), chunk_rows):
        batch = data_rows[start : start + chunk_rows]
        lines: list[str] = []
        if start == 0 and preamble:
            lines.append("Title: " + " | ".join(preamble))
        lines.append(f"Sheet {sheet_name} columns: {', '.join(h for h in headers if h)}")
        for offset, row in enumerate(batch, start=start + 1):
            pairs = [
                f"{headers[i] if i < len(headers) and headers[i] else f'col_{i + 1}'}={val}"
                for i, val in enumerate(row)
                if val
            ]
            if pairs:
                lines.append(f"Row {offset}: " + "; ".join(pairs))
        end = start + len(batch)
        label = (
            f"Sheet: {sheet_name} (Rows {start + 1}-{end})"
            if len(data_rows) > chunk_rows
            else f"Sheet: {sheet_name}"
        )
        segments.append(
            ParsedSegment(
                text="\n".join(lines),
                page_or_section=label,
                metadata={"sheet": sheet_name, "row_start": start + 1, "row_end": end},
            )
        )
    return segments


def _parse_xlsx(path: Path) -> list[ParsedSegment]:
    import openpyxl

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    segments: list[ParsedSegment] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = [["" if v is None else str(v) for v in row] for row in ws.iter_rows(values_only=True)]
            segments.extend(_rows_to_segments(sheet_name, rows))
    finally:
        wb.close()
    return segments


def _parse_xls(path: Path) -> list[ParsedSegment]:
    import xlrd

    book = xlrd.open_workbook(str(path))
    segments: list[ParsedSegment] = []
    for sheet_name in book.sheet_names():
        sheet = book.sheet_by_name(sheet_name)
        rows = [[str(sheet.cell_value(r, c)) for c in range(sheet.ncols)] for r in range(sheet.nrows)]
        segments.extend(_rows_to_segments(sheet_name, rows))
    return segments


def _read_csv_with_fallback(path: Path) -> list[list[str]]:
    raw_bytes = path.read_bytes()
    decoded: str | None = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            decoded = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        decoded = raw_bytes.decode("utf-8", errors="replace")
    return list(csv.reader(decoded.splitlines()))


def _parse_csv(path: Path, chunk_rows: int = 20) -> list[ParsedSegment]:
    reader = _read_csv_with_fallback(path)
    cleaned = [[c.strip() for c in r] for r in reader if any(c.strip() for c in r)]
    if not cleaned:
        return []
    headers = cleaned[0]
    data_rows = cleaned[1:]
    if not data_rows:
        return [ParsedSegment(text=" | ".join(headers), page_or_section="Rows 1-1")]

    segments: list[ParsedSegment] = []
    for start in range(0, len(data_rows), chunk_rows):
        batch = data_rows[start : start + chunk_rows]
        lines = [f"Columns: {', '.join(headers)}"]
        for offset, row in enumerate(batch, start=start + 1):
            pairs = [
                f"{headers[i] if i < len(headers) and headers[i] else f'col_{i + 1}'}={val}"
                for i, val in enumerate(row)
                if val
            ]
            if pairs:
                lines.append(f"Row {offset}: " + "; ".join(pairs))
        end = start + len(batch)
        segments.append(
            ParsedSegment(
                text="\n".join(lines),
                page_or_section=f"Rows {start + 1}-{end}",
                metadata={"row_start": start + 1, "row_end": end},
            )
        )
    return segments


def parse_document(
    path: Path,
    project_id: str,
    workspace_root: Path | None = None,
    extra_taxonomy_rules: list[dict[str, Any]] | None = None,
) -> tuple[DocumentMetadata, list[ParsedSegment]]:
    """Parse a supported document file into provenance- and tier-tagged segments."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {ext}")

    stat = path.stat()
    file_hash = compute_file_hash(path)

    if workspace_root is not None:
        try:
            rel_path = path.relative_to(workspace_root).as_posix()
        except ValueError:
            try:
                rel_path = path.resolve().relative_to(workspace_root.resolve()).as_posix()
            except ValueError:
                rel_path = path.name
    else:
        rel_path = path.name

    page_count: int | None = None
    extraction_status: str = "ok"

    if ext == ".pdf":
        segments, page_count = _parse_pdf(path)
        total_chars = sum(len(seg.text.strip()) for seg in segments)
        if page_count > 0 and (not segments or total_chars / max(1, page_count) < 20):
            extraction_status = "ocr_required"
    else:
        dispatch = {
            ".md": _parse_markdown,
            ".txt": _parse_txt,
            ".docx": _parse_docx,
            ".pptx": _parse_pptx,
            ".xlsx": _parse_xlsx,
            ".xls": _parse_xls,
            ".csv": _parse_csv,
        }
        segments = dispatch[ext](path)
        if not segments:
            extraction_status = "empty"

    combined_head = "\n".join(seg.text for seg in segments[:2])
    source_date = _extract_source_date(combined_head, path.name, stat.st_mtime)
    doc_category, source_tier, entity_scope = classify_document(
        relative_path=rel_path,
        doc_name=path.name,
        extra_rules=extra_taxonomy_rules,
    )

    meta = DocumentMetadata(
        project_id=project_id,
        doc_id=make_doc_id(project_id, rel_path),
        doc_name=path.name,
        relative_path=rel_path,
        doc_type=ext.lstrip("."),
        source_date=source_date,
        file_hash=file_hash,
        mtime=stat.st_mtime,
        size_bytes=stat.st_size,
        segment_count=len(segments),
        doc_category=doc_category,
        source_tier=source_tier,  # type: ignore[arg-type]
        entity_scope=entity_scope,  # type: ignore[arg-type]
        extraction_status=extraction_status,  # type: ignore[arg-type]
        page_count=page_count,
    )
    return meta, segments
