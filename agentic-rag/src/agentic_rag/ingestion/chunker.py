"""Step 2 - Structure-aware chunking (300-800 tokens, small overlap) + metadata.

Docling's HybridChunker splits on document structure (sections, tables, lists)
and then on token count; `merge_peers` merges undersized siblings under the same
heading, which approximates the 300-token floor. We add a small token overlap
ourselves because the chunker doesn't.
"""
from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from functools import lru_cache

import tiktoken

from agentic_rag.config import get_settings
from agentic_rag.ingestion.models import Chunk
from agentic_rag.ingestion.parser import ParsedDoc


@lru_cache
def _encoder():
    return tiktoken.get_encoding("cl100k_base")


def _tokens(text: str) -> list[int]:
    return _encoder().encode(text)


def _tail(text: str, n_tokens: int) -> str:
    toks = _tokens(text)
    return _encoder().decode(toks[-n_tokens:]) if len(toks) > n_tokens else text


def _chunk_id(source: str, ordinal: int, text: str) -> str:
    return hashlib.sha1(f"{source}|{ordinal}|{text}".encode()).hexdigest()


class StructuralChunker:
    def __init__(self) -> None:
        s = get_settings()
        self.min_tokens, self.max_tokens, self.overlap = (
            s.chunk_min_tokens, s.chunk_max_tokens, s.chunk_overlap_tokens)
        self._docling_chunker = None

    def _get_docling_chunker(self):
        if self._docling_chunker is None:
            from docling.chunking import HybridChunker
            from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer

            self._docling_chunker = HybridChunker(
                tokenizer=OpenAITokenizer(tokenizer=_encoder(), max_tokens=self.max_tokens),
                merge_peers=True,
            )
        return self._docling_chunker

    def chunk(self, parsed: ParsedDoc, doc_hash: str) -> list[Chunk]:
        source = parsed.path.as_posix()
        date = datetime.fromtimestamp(parsed.path.stat().st_mtime, tz=UTC).date().isoformat()
        raw = (self._from_docling(parsed) if parsed.docling_doc is not None
               else self._from_text(parsed))

        chunks: list[Chunk] = []
        prev_text = ""
        for i, (text, section, page) in enumerate(raw):
            body = text
            # Small overlap only within the same section to avoid bleeding topics.
            if prev_text and chunks and chunks[-1].section == section:
                body = _tail(prev_text, self.overlap) + "\n" + text
            breadcrumb = f"[{section}]\n" if section else ""
            chunks.append(Chunk(
                chunk_id=_chunk_id(source, i, body), text=breadcrumb + body,
                source=source, doc_hash=doc_hash, page=page, section=section,
                date=date, ordinal=i,
            ))
            prev_text = text
        return chunks

    # --- backends ---------------------------------------------------------
    def _from_docling(self, parsed: ParsedDoc):
        for ch in self._get_docling_chunker().chunk(dl_doc=parsed.docling_doc):
            headings = getattr(ch.meta, "headings", None) or []
            page = None
            for item in getattr(ch.meta, "doc_items", []) or []:
                if item.prov:
                    page = item.prov[0].page_no
                    break
            # Tables are serialised as markdown by the chunker, so they stay intact.
            yield ch.text, " > ".join(headings) or None, page

    def _from_text(self, parsed: ParsedDoc):
        """Chunk plain-text fallback documents by paragraphs up to max_tokens."""
        text = (parsed.fallback_text or "").strip()
        if not text:
            return
        buf: list[str] = []
        for para in (p.strip() for p in text.split("\n\n") if p.strip()):
            candidate = "\n\n".join([*buf, para])
            if buf and len(_tokens(candidate)) > self.max_tokens:
                yield "\n\n".join(buf), None, None
                buf = [para]
            else:
                buf.append(para)
        if buf:
            yield "\n\n".join(buf), None, None
