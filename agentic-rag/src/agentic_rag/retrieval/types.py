from typing import Literal

from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    id: str
    text: str
    source: str
    page: int | None = None
    section: str | None = None
    score: float = 0.0
    origin: Literal["vectorstore", "web"] = "vectorstore"

    def citation_label(self) -> str:
        parts = [self.source]
        if self.section:
            parts.append(self.section)
        if self.page is not None:
            parts.append(f"p.{self.page}")
        return " · ".join(parts)
