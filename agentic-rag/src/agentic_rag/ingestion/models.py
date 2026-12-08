from dataclasses import dataclass, field


@dataclass
class Chunk:
    chunk_id: str          # deterministic: sha1(source + ordinal + text)
    text: str              # text with heading breadcrumb prepended (what gets embedded)
    source: str            # file path / URL
    doc_hash: str          # content hash of the whole file (incremental re-index key)
    page: int | None = None
    section: str | None = None
    date: str | None = None
    ordinal: int = 0
    extra: dict = field(default_factory=dict)

    def payload(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "doc_hash": self.doc_hash,
            "page": self.page,
            "section": self.section,
            "date": self.date,
            "ordinal": self.ordinal,
            **self.extra,
        }
