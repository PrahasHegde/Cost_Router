"""Web search. Returns titles, addresses and excerpts, never whole pages.

The service does not open the pages itself: a search result could otherwise make
it request addresses inside its own network.
"""

import logging
import re
from email.utils import parsedate_to_datetime

import httpx

from app.config import settings
from app.infra.providers import ProviderError, provider

log = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
TIMEOUT_SECONDS = 8
MAX_TITLE = 200
MAX_EXCERPT = 1200  # characters


class WebSearchError(ProviderError):
    """The search failed, was refused or found nothing."""


def enabled() -> bool:
    return settings.web_search != "off"


def search(query: str) -> list[dict]:
    """Results as {"title", "url", "text", "date"}, best first. Never an empty list."""
    engine = settings.web_search
    if engine == "off":
        raise WebSearchError("web search is switched off")
    if engine == "tavily" or (engine == "auto" and settings.tavily_api_key):
        try:
            return _usable(_tavily(query))
        except WebSearchError as exc:
            if engine == "tavily":
                raise
            log.warning("%s, trying the keyless search", exc)
    return _usable(_keyless(query))


def _usable(found: list[tuple]) -> list[dict]:
    results = []
    for title, url, text, date in found:
        text = re.sub(r"\s+", " ", text or "").strip()
        if text and re.match(r"https?://[^/\s]", url or ""):
            title = re.sub(r"\s+", " ", title or "").strip() or url
            results.append(
                {
                    "title": title[:MAX_TITLE],
                    "url": url,
                    "text": text[:MAX_EXCERPT],
                    "date": _day(date),
                }
            )
    if not results:
        raise WebSearchError("the web search found nothing usable")
    return results[: settings.web_results]


def _day(date: str | None) -> str | None:
    try:
        return f"{parsedate_to_datetime(date):%d %B %Y}" if date else None
    except ValueError:
        return None


def _tavily(query: str) -> list[tuple]:
    try:
        response = provider.http.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {settings.tavily_api_key}"},
            json={
                "query": query[:400],
                "max_results": settings.web_results,
                "search_depth": settings.tavily_search_depth,
                "include_published_date": True,
            },
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return [
            (r.get("title"), r.get("url"), r.get("content"), r.get("published_date"))
            for r in response.json()["results"]
        ]
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise WebSearchError(f"Tavily failed: {exc!r}") from exc


def _keyless(query: str) -> list[tuple]:
    """Public search engines through the ddgs package. They may refuse at any time."""
    from ddgs import DDGS  # not needed with Tavily

    try:
        found = DDGS(timeout=TIMEOUT_SECONDS).text(
            query[:400], max_results=settings.web_results * 2
        )
    except Exception as exc:  # the package also lets errors of its HTTP client pass
        raise WebSearchError(f"keyless web search failed: {exc!r}") from exc
    return [(r.get("title"), r.get("href"), r.get("body"), None) for r in found]
