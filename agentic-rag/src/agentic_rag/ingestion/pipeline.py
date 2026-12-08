"""Offline & API ingestion pipeline:  rag-ingest data/raw  [--full]"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer

from agentic_rag.config import get_settings
from agentic_rag.ingestion.chunker import StructuralChunker
from agentic_rag.ingestion.embedder import get_embedder
from agentic_rag.ingestion.indexer import get_indexer
from agentic_rag.ingestion.manifest import Manifest
from agentic_rag.ingestion.parser import SUPPORTED, DocumentParser

app = typer.Typer(add_completion=False)
log = logging.getLogger("ingest")


def discover(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED and p.is_file())


def ingest_directory(root: Path | None = None, full: bool = False) -> dict:
    s = get_settings()
    target_root = root or s.raw_dir()
    target_root.mkdir(parents=True, exist_ok=True)

    manifest = Manifest(s.manifest_path)
    if full:
        manifest.entries = {}
    plan = manifest.plan(discover(target_root))
    log.info("new=%d changed=%d deleted=%d unchanged=%d",
             len(plan.to_index), len(plan.to_reindex), len(plan.to_delete), plan.unchanged)

    chunks_indexed = 0
    failed: list[str] = []
    if plan.to_index or plan.to_reindex or plan.to_delete:
        indexer = get_indexer(get_embedder())
        for source in plan.to_delete:
            indexer.delete_source(source)
            manifest.forget(source)

        if plan.to_index or plan.to_reindex:
            parser, chunker = DocumentParser(), StructuralChunker()
            for path, h in [*plan.to_index, *plan.to_reindex]:
                key = path.as_posix()
                try:
                    indexer.delete_source(key)
                    chunks = chunker.chunk(parser.parse(path), doc_hash=h)
                    if chunks:
                        indexer.upsert(chunks)
                    chunks_indexed += len(chunks)
                    manifest.record(key, h)
                    manifest.save()
                    log.info("indexed %s (%d chunks)", key, len(chunks))
                except Exception:
                    failed.append(key)
                    log.exception("failed on %s; will retry next run", key)
    manifest.save()
    return {
        "new": len(plan.to_index),
        "changed": len(plan.to_reindex),
        "deleted": len(plan.to_delete),
        "unchanged": plan.unchanged,
        "chunks_indexed": chunks_indexed,
        "failed": failed,
    }


@app.command()
def run(root: Annotated[Path | None, typer.Argument()] = None,
        full: Annotated[bool, typer.Option(help="Ignore manifest and rebuild everything")] = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = ingest_directory(root=root, full=full)
    typer.echo(summary)


if __name__ == "__main__":
    app()
