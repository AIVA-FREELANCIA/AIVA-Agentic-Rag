# modules/source_view.py
"""Ways to look at an uploaded file: as Markdown, or (PDF only) one page as a picture."""

import csv
import threading
from collections import Counter
from pathlib import Path

# PyMuPDF is not thread-safe: everything that opens a PDF takes this lock.
PDF_LOCK = threading.Lock()
MAX_SIDE = 1500   # pixels, longest side of a page picture


class ViewError(Exception):
    pass


def _table(rows):
    rows = [[str("" if c is None else c).replace("|", "\\|").replace("\n", " ").strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(map(len, rows))
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(r) + " |" for r in rows]
    lines.insert(1, "|" + " --- |" * width)
    return "\n".join(lines)


def _open_pdf(path):
    import fitz
    try:
        doc = fitz.open(str(path))
    except Exception:
        raise ViewError("This PDF could not be opened.")
    if doc.needs_pass:
        doc.close()
        raise ViewError("This PDF has a password.")
    return doc


def _pdf(path):
    pages, sizes = [], Counter()
    with PDF_LOCK, _open_pdf(path) as doc:
        for page in doc:
            text_blocks = []
            for b in page.get_text("dict")["blocks"]:
                lines = []
                for line in b.get("lines", []):
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    if text:
                        size = round(max(s["size"] for s in line["spans"]))
                        sizes[size] += len(text)
                        lines.append((size, text))
                if lines:
                    text_blocks.append(lines)
            pages.append((text_blocks, len(page.get_images())))
    body = sizes.most_common(1)[0][0] if sizes else 0
    out = []
    for n, (blocks, images) in enumerate(pages, 1):
        out.append(f"## Page {n}")
        for lines in blocks:
            para = []
            for size, text in lines:
                if size >= body * 1.2 and len(text) < 120:
                    if para:
                        out.append(" ".join(para).strip())
                        para = []
                    out.append("### " + text)
                elif text[0] in "•●▪◦":
                    para.append("\n- " + text[1:].strip())
                else:
                    para.append(text)
            if para:
                out.append(" ".join(para).strip())
        if not blocks:
            out.append("*No text on this page. Open Pages to see it.*")
        elif images:
            out.append(f"*{images} image(s) on this page. Open Pages to see them.*")
    return "\n\n".join(out)


def _docx(path):
    from docx import Document
    from docx.table import Table
    out = []
    for item in Document(str(path)).iter_inner_content():
        if isinstance(item, Table):
            out.append(_table([c.text for c in r.cells] for r in item.rows))
            continue
        text, style = item.text.strip(), (item.style.name if item.style is not None else "")
        if not text:
            continue
        if style == "Title":
            text = "# " + text
        elif style.startswith("Heading"):
            level = style.split()[-1]
            text = "#" * min(int(level) if level.isdigit() else 2, 6) + " " + text
        elif style.startswith("List"):
            text = "- " + text
        out.append(text)
    return "\n\n".join(out)


def _pptx(path):
    from pptx import Presentation
    out = []
    for n, slide in enumerate(Presentation(str(path)).slides, 1):
        out.append(f"## Slide {n}")
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                out.append(shape.text_frame.text.strip())
            if getattr(shape, "has_table", False) and shape.has_table:
                out.append(_table([c.text for c in r.cells] for r in shape.table.rows))
    return "\n\n".join(out)


def _xlsx(path):
    import openpyxl
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    out = []
    for ws in wb.worksheets:
        out += [f"## {ws.title}", _table(ws.iter_rows(values_only=True))]
    wb.close()
    return "\n\n".join(out)


def _csv(path):
    with open(path, encoding="utf-8-sig", errors="ignore", newline="") as f:
        return _table(list(csv.reader(f)))


def to_markdown(path) -> str:
    path = Path(path)
    convert = {".pdf": _pdf, ".docx": _docx, ".pptx": _pptx, ".xlsx": _xlsx, ".csv": _csv}.get(path.suffix.lower())
    if convert is None:
        return path.read_text(encoding="utf-8", errors="ignore")
    try:
        return convert(path)
    except ViewError:
        raise
    except Exception:
        raise ViewError("This file could not be converted.")


def page_count(path) -> int:
    if Path(path).suffix.lower() != ".pdf":
        return 0
    with PDF_LOCK, _open_pdf(path) as doc:
        return doc.page_count


def page_jpeg(path, number: int):
    """(jpeg bytes, page count) for page `number`, counted from 1."""
    import fitz
    if Path(path).suffix.lower() != ".pdf":
        raise ViewError("Only PDF pages can be viewed.")
    with PDF_LOCK, _open_pdf(path) as doc:
        if not 1 <= number <= doc.page_count:
            raise ViewError(f"This PDF has pages 1 to {doc.page_count}.")
        page = doc[number - 1]
        zoom = MAX_SIDE / max(page.rect.width, page.rect.height, 1)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return pix.tobytes("jpeg", jpg_quality=80), doc.page_count
