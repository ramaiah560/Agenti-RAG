ROUTER = """You route questions for a document assistant.
The indexed knowledge base covers: {kb_description}

What we know about the user:
{memories}

Conversation summary: {summary}
Recent messages:
{history}

Question: {question}

Rewrite the question so it stands alone, then choose a route."""

REWRITER = """You write search queries for a hybrid (BM25 + vector) search over documents.
Question: {question}
{feedback}
Choose a strategy and produce queries. Prefer concrete terms likely to appear in the documents."""

REWRITE_FEEDBACK = """A previous search with these queries found nothing relevant:
{previous}
Reason: {reason}
Try different wording, synonyms, broader or narrower scope."""

GRADER = """Question: {question}

Document chunk:
\"\"\"{chunk}\"\"\"

Is this chunk relevant to answering the question? Be lenient on partial relevance,
strict on topic mismatch."""

GENERATOR = """Answer using ONLY the numbered sources.
Be very concise: 1-3 short sentences (under 60 words), no filler or long lists unless asked.
Cite every factual sentence with [n]. If the sources don't cover it, say so in one short sentence.

About the user (tone/format only, never a factual source):
{memories}

Summary: {summary}

Sources:
{context}

Question: {question}
{feedback}"""

GENERATOR_FEEDBACK = """Your previous draft contained claims NOT supported by the sources:
{claims}
Rewrite briefly without them, or say the sources don't cover them."""

DIRECT = """Reply very briefly in 1-2 short sentences (under 40 words). No filler or sources needed.
About the user: {memories}
Summary: {summary}
Recent messages:
{history}
Message: {question}"""

GROUNDING = """Check an answer against its sources.

Sources:
{context}

Question: {question}
Answer: {answer}

grounded = every factual claim is supported by some source.
answers_question = the answer addresses what was asked (a clear "the sources don't say" counts
as answering if the sources really don't contain it)."""

MEMORY_EXTRACT = """Extract durable information about the USER from this exchange:
their role, projects, stack, constraints, stated preferences (format, depth, language), goals.
Ignore facts about the documents. Ignore anything already known.

Already known:
{existing}

User: {question}
Assistant: {answer}"""

SUMMARIZE = """Extend the running summary of this conversation with the new messages.
Keep it under 200 words; keep names, decisions and open questions.

Current summary: {summary}

New messages:
{messages}"""
