"""Step 1 - Parse PDF / HTML / DOCX / MD / TXT keeping tables and headings.

Docling is the primary parser (layout model, table structure, reading order).
Plain-text / DOCX / HTML readers act as a lightweight fallback.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".html", ".htm", ".docx", ".md", ".txt"}


@dataclass
class ParsedDoc:
    path: Path
    docling_doc: object | None = None
    fallback_text: str | None = None


def _fallback_read(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".docx":
        from docx import Document

        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        return "\n\n".join(parts)

    raw = path.read_text(encoding="utf-8", errors="replace")
    if ext in {".html", ".htm"}:
        from bs4 import BeautifulSoup

        return BeautifulSoup(raw, "html.parser").get_text(separator="\n", strip=True)
    return raw


class DocumentParser:
    def __init__(self) -> None:
        self._converter = None

    def _get_converter(self):
        if self._converter is None:
            from docling.document_converter import DocumentConverter

            self._converter = DocumentConverter()
        return self._converter

    def parse(self, path: Path) -> ParsedDoc:
        if path.suffix.lower() == ".txt":
            return ParsedDoc(path=path, fallback_text=_fallback_read(path))
        try:
            result = self._get_converter().convert(str(path))
            return ParsedDoc(path=path, docling_doc=result.document)
        except Exception as exc:
            if path.suffix.lower() == ".pdf":
                raise
            log.warning("Docling failed on %s (%s); using lightweight fallback", path, exc)
            return ParsedDoc(path=path, fallback_text=_fallback_read(path))
