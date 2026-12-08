"""Model factories with Groq primary and automatic Gemini fallback."""
from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from agentic_rag.config import get_settings, has_env_key


def _structured_one(model, schema):
    if "groq" in type(model).__module__.lower():
        return model.with_structured_output(schema, method="json_schema")
    return model.with_structured_output(schema)


class FallbackLLM:
    """Wrap primary and fallback chat models across invoke, batch, and structured output."""

    def __init__(self, primary: BaseChatModel, fallback: BaseChatModel | None = None) -> None:
        self.primary = primary
        self.fallback = fallback
        self._runner = primary.with_fallbacks([fallback]) if fallback is not None else primary

    def invoke(self, *args, **kwargs):
        return self._runner.invoke(*args, **kwargs)

    def batch(self, *args, **kwargs):
        return self._runner.batch(*args, **kwargs)

    def with_structured_output(self, schema):
        primary_structured = _structured_one(self.primary, schema)
        if self.fallback is None:
            return primary_structured
        return primary_structured.with_fallbacks([_structured_one(self.fallback, schema)])


def _build_tier(primary_id: str, fallback_id: str, **kwargs) -> BaseChatModel | FallbackLLM:
    has_groq = has_env_key("GROQ_API_KEY")
    has_gemini = has_env_key("GEMINI_API_KEY") or has_env_key("GOOGLE_API_KEY")

    if primary_id.startswith("groq:") and not has_groq and has_gemini:
        return init_chat_model(fallback_id, **kwargs)

    primary = init_chat_model(primary_id, **kwargs)
    if has_gemini and fallback_id and fallback_id != primary_id:
        fallback = init_chat_model(fallback_id, **kwargs)
        return FallbackLLM(primary, fallback)
    return primary


@lru_cache
def chat_llm() -> BaseChatModel | FallbackLLM:
    s = get_settings()
    return _build_tier(s.chat_model, s.fallback_chat_model, temperature=0.1, max_tokens=s.chat_max_tokens)


@lru_cache
def judge_llm() -> BaseChatModel | FallbackLLM:
    s = get_settings()
    return _build_tier(s.grader_model, s.fallback_grader_model, temperature=0)


def structured(llm, schema):
    if isinstance(llm, FallbackLLM):
        return llm.with_structured_output(schema)
    return _structured_one(llm, schema)


def msg_text(msg) -> str:
    """Normalize str or Gemini-style content block lists to plain text."""
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            b["text"]
            if isinstance(b, dict) and b.get("type") == "text"
            else (b if isinstance(b, str) else "")
            for b in content
        ]
        return "".join(parts).strip()
    return str(content)
