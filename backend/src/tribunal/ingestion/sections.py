"""Topic sections proposed by a model from a digest of each page's leading lines."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from tribunal.generation.calls import call_with_retries
from tribunal.generation.draft import DraftInvalid, clean_reply
from tribunal.generation.prompts import render
from tribunal.generation.providers.base import ProviderError
from tribunal.ingestion.outline import OutlineEntry, norm_line, repeated_lines
from tribunal.runtime_config import ConfigSnapshot
from tribunal.textpolicy import TextPolicy

if TYPE_CHECKING:
    from tribunal.context import AppContext

log = logging.getLogger(__name__)

_LINE_CHARS = 120
_TITLE_CHARS = 120


class SectionsInvalid(ValueError):
    pass


def _leading(text: str, repeated: set[str]) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line and norm_line(line) not in repeated:
            out.append(line[:_LINE_CHARS])
            if len(out) == 2:
                break
    return out


def page_digest(pages: dict[int, str], page_count: int, max_chars: int) -> tuple[str, int]:
    """One line per page and the last page the digest covers; shortened, then cut, to fit max_chars."""
    repeated = repeated_lines(pages)
    leading = [(n, _leading(pages.get(n, ""), repeated)) for n in range(1, page_count + 1)]

    def row(n: int, lines: list[str], keep: int) -> str:
        return f"p{n}: " + (" | ".join(lines[:keep]) if lines else "(no text)")

    for keep in (2, 1):
        text = "\n".join(row(n, lines, keep) for n, lines in leading)
        if len(text) <= max_chars:
            return text, page_count
    kept: list[str] = []
    size = -1  # no newline before the first row
    for n, lines in leading:
        r = row(n, lines, 1)
        if size + 1 + len(r) > max_chars:
            break
        kept.append(r)
        size += 1 + len(r)
    return "\n".join(kept), len(kept)


def parse_sections(text: str, policy: TextPolicy, last_page: int, min_sections: int,
                   max_sections: int) -> list[OutlineEntry]:
    try:
        data = clean_reply(text, policy)
    except DraftInvalid as exc:
        raise SectionsInvalid("; ".join(exc.problems)) from None
    sections = data.get("sections")
    if not isinstance(sections, list):
        raise SectionsInvalid("reply has no sections list")
    if not min_sections <= len(sections) <= max_sections:
        raise SectionsInvalid(f"{len(sections)} sections; expected {min_sections} to {max_sections}")
    out: list[OutlineEntry] = []
    seen: set[str] = set()
    previous_end = 0
    for i, s in enumerate(sections, start=1):
        if not isinstance(s, dict):
            raise SectionsInvalid(f"section {i} is not an object")
        title, first, last = s.get("title"), s.get("first_page"), s.get("last_page")
        title = " ".join(title.split()) if isinstance(title, str) else ""  # the policy may leave double spaces
        if not title:
            raise SectionsInvalid(f"section {i} has no title")
        if len(title) > _TITLE_CHARS:
            raise SectionsInvalid(f"section {i} title is longer than {_TITLE_CHARS} characters")
        if title.lower() in seen:
            raise SectionsInvalid(f"section {i} repeats the title '{title}'")
        if type(first) is not int or type(last) is not int:
            raise SectionsInvalid(f"section {i} pages must be integers")
        if not 1 <= first <= last <= last_page:
            raise SectionsInvalid(f"section {i} pages {first}-{last} are outside 1-{last_page}")
        if first <= previous_end:
            raise SectionsInvalid(f"section {i} overlaps or precedes the section before it")
        seen.add(title.lower())
        previous_end = last
        out.append(OutlineEntry(title, first, last, "model"))
    return out


def propose_sections(ctx: AppContext, snapshot: ConfigSnapshot, pages: dict[int, str],
                     page_count: int) -> list[OutlineEntry] | None:
    """The outliner's sections, or None (logged) when the model fails or its proposal is invalid."""
    cfg = snapshot.config
    o = cfg.ingestion.outline
    digest, last_page = page_digest(pages, page_count, o.model_digest_max_chars)
    provider, role = ctx.provider(snapshot, "outliner")
    system, user = render(cfg.prompts[role.prompt], digest_block=digest, page_count=page_count,
                          last_page=last_page, min_sections=o.model_min_sections, max_sections=o.model_max_sections)
    try:
        result = call_with_retries(lambda: provider.complete(role, system, user), cfg.retries)
        return parse_sections(result.text, ctx.policy(snapshot), last_page, o.model_min_sections,
                              o.model_max_sections)
    except (ProviderError, SectionsInvalid) as exc:
        log.warning("outline model fallback: %s", exc)
        return None
    except Exception as exc:  # any other failure on the model path must not fail the upload either
        log.warning("outline model fallback: unexpected %s: %s", type(exc).__name__, exc, exc_info=True)
        return None
