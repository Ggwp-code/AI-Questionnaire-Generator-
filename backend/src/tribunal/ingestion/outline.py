"""Topic outline from bookmarks, model-proposed sections or numbered headings."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from tribunal.runtime_config import OutlineConfig

_HEADING = re.compile(r"(?i)^(?:chapter\s+)?\d+(?:\.\d+)*\.?\s+\S.{1,80}$")
_DIGITS = re.compile(r"\d+")


@dataclass
class OutlineEntry:
    title: str
    page_start: int
    page_end: int
    source: str


def norm_line(line: str) -> str:
    return _DIGITS.sub("#", line.strip().lower())


def repeated_lines(pages: dict[int, str]) -> set[str]:
    """Normalized lines on more than half of the pages: footers and running headers."""
    if len(pages) < 4:
        return set()
    counts = Counter(key for text in pages.values()
                     for key in {norm_line(line) for line in text.splitlines() if line.strip()})
    return {key for key, n in counts.items() if n * 2 > len(pages)}


def build_outline(
    toc: list[tuple[str, int]], pages: dict[int, str], cfg: OutlineConfig, page_count: int,
    proposed: list[OutlineEntry] | None = None,
) -> list[OutlineEntry]:
    # use_contents_page is not implemented in this build.
    if proposed and not (cfg.use_bookmarks and toc):
        return proposed[: cfg.max_topics]
    found: list[tuple[str, int]] = []
    source = ""
    if cfg.use_bookmarks and toc:
        found, source = list(toc), "bookmark"
    elif cfg.use_headings:
        seen: set[str] = set()
        repeated = repeated_lines(pages)
        source = "heading"
        for page in sorted(pages):
            for line in pages[page].splitlines():
                line = line.strip()
                if _HEADING.match(line) and line.lower() not in seen and norm_line(line) not in repeated:
                    seen.add(line.lower())
                    found.append((line, page))
    found = found[: cfg.max_topics]
    out = []
    for i, (title, start) in enumerate(found):
        end = found[i + 1][1] - 1 if i + 1 < len(found) else page_count
        out.append(OutlineEntry(title, start, max(end, start), source))
    return out
