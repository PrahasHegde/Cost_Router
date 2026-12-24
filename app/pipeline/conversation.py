"""Follow-up questions: turn "and in Spain?" into a question that stands alone.

Search, routing and the cache all work on single questions. Rewriting a follow-up
once keeps them unaware of conversations, and its answer can still be reused.
"""

import logging
import re

from app.infra.providers import Generation, ProviderError, provider

log = logging.getLogger(__name__)

MAX_MESSAGES = 6
MAX_CHARS = 1500  # per message

REFERS_BACK = re.compile(
    r"^(and|but|so|also|then|ok|okay|yes|no|really|what about|how about|are you sure|"
    r"go on|tell me more)\b"
    r"|\b(it|its|that|this|these|those|they|them|their|he|him|his|she|her|there|one|ones|"
    r"same|above|previous|earlier|former|latter|instead|else|shorter|simpler|longer)\b",
    re.I,
)
# "Explain more" continues a conversation, "Explain how a vaccine works" does not.
SHORT = 3  # words

REWRITE_PROMPT = (
    "You prepare messages for a search system that cannot see the conversation. "
    "Rewrite the user's last message so that it can be understood on its own: replace "
    "references such as 'it' or 'there' with what they stand for. Keep its language, "
    "meaning and level of detail. If it asks to change or continue an earlier answer, "
    "include the text that is needed. If it already stands alone, repeat it unchanged. "
    "Reply with the rewritten message only. Never answer it."
)


def refers_back(query: str) -> bool:
    """A cheap guess, so that independent questions do not cost an extra call."""
    return len(query.split()) <= SHORT or bool(REFERS_BACK.search(query))


def standalone(
    query: str, history: list[dict], allow_large: bool = True
) -> tuple[str, Generation | None]:
    """Return the question to answer, and the generation if a model was needed.

    Fails if no model is available. Going on without the context would give a
    confident answer to a different question.
    """
    if not history or not refers_back(query):
        return query, None
    talk = "\n\n".join(
        f"{m['role'].capitalize()}: {m['content'][:MAX_CHARS]}"
        for m in history[-MAX_MESSAGES:]
    )
    prompt = f"<conversation>\n{talk}\n</conversation>\n\nLast message: {query}"
    try:
        result = provider.generate("small", REWRITE_PROMPT, prompt, max_tokens=512)
    except ProviderError:
        if not allow_large:
            raise
        log.warning("small model failed, rewriting with the large one", exc_info=True)
        result = provider.generate("large", REWRITE_PROMPT, prompt, max_tokens=512)
    if result.truncated:
        return query, result
    return result.answer.removeprefix("Last message:").strip() or query, result
