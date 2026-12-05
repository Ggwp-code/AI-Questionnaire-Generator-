from __future__ import annotations

import json
import logging

import pytest
from conftest import DECK_PAGES

from tribunal.generation.providers.base import ProviderError
from tribunal.ingestion.sections import SectionsInvalid, page_digest, parse_sections, propose_sections


def _tag(n: int) -> str:
    return chr(65 + n % 26) + chr(65 + n // 26 % 26)  # letters, so no line repeats across pages


def test_digest_format():
    pages = {1: "Title A\nsub a\nmore", 2: "", 3: "Title C"}
    digest, last = page_digest(pages, 3, 10_000)
    assert digest.splitlines() == ["p1: Title A | sub a", "p2: (no text)", "p3: Title C"]
    assert last == 3


def test_digest_drops_repeated_lines_and_cuts_long_lines():
    names = ["Alpha", "Beta", "Gamma", "Delta"]  # digits alone would make these lines repeat
    pages = {n: f"{names[n - 1]} {'x' * 200}\nGo, change the world {n}\nAbout {names[n - 1]}" for n in range(1, 5)}
    line = page_digest(pages, 4, 10_000)[0].splitlines()[0]
    assert line == "p1: " + ("Alpha " + "x" * 200)[:120] + " | About Alpha"


def test_digest_cap_keeps_first_lines_then_cuts():
    pages = {n: f"Heading {_tag(n)}\nDetail {_tag(n)} " + "y" * 100 for n in range(1, 601)}
    digest, last = page_digest(pages, 600, 8_000)
    assert len(digest) <= 8_000 and " | " not in digest
    assert 1 < last < 600 and digest.splitlines()[-1].startswith(f"p{last}: ")


def test_digest_cap_first_lines_only_when_they_fit():
    pages = {n: f"Heading {_tag(n)}\nDetail {_tag(n)} " + "y" * 100 for n in range(1, 101)}
    digest, last = page_digest(pages, 100, 3_000)
    assert last == 100 and " | " not in digest


def _reply(*sections) -> str:
    return json.dumps({"sections": [{"title": t, "first_page": a, "last_page": b} for t, a, b in sections]})


def test_parse_sections_valid(policy):
    out = parse_sections(_reply(("Snooping", 3, 9), ("Directories", 11, 20)), policy, 20, 1, 12)
    assert [(e.title, e.page_start, e.page_end, e.source) for e in out] == [
        ("Snooping", 3, 9, "model"), ("Directories", 11, 20, "model")]


def test_parse_sections_accepts_a_fenced_reply(policy):
    reply = '```json\n{"sections": [{"title": "A", "first_page": 1, "last_page": 2}]}\n```'
    assert len(parse_sections(reply, policy, 2, 1, 12)) == 1


def test_parse_sections_cleans_titles(policy):
    reply = '{"sections": [{"title": "Cache \\ud83d\\ude00 coherence", "first_page": 1, "last_page": 2}]}'
    assert "\U0001F600" not in parse_sections(reply, policy, 2, 1, 12)[0].title


_TWO = (("Alpha", 1, 5), ("Beta", 6, 9))
_BAD = {
    "prose": 'Here you go: {"sections": []}',
    "not_object": "[]",
    "no_sections": "{}",
    "too_few": _reply(("Alpha", 1, 5)),
    "too_many": _reply(*[(f"S{c}", i * 2 + 1, i * 2 + 2) for i, c in enumerate("abcde")]),
    "empty_title": _reply(("  ", 1, 5), ("Beta", 6, 9)),
    "long_title": _reply(("x" * 121, 1, 5), ("Beta", 6, 9)),
    "duplicate_title": _reply(("Alpha", 1, 5), ("alpha", 6, 9)),
    "string_page": '{"sections": [{"title": "Alpha", "first_page": "3", "last_page": 5}, '
                   '{"title": "Beta", "first_page": 6, "last_page": 9}]}',
    "float_page": '{"sections": [{"title": "Alpha", "first_page": 3.0, "last_page": 5}, '
                  '{"title": "Beta", "first_page": 6, "last_page": 9}]}',
    "bool_page": '{"sections": [{"title": "Alpha", "first_page": true, "last_page": 5}, '
                 '{"title": "Beta", "first_page": 6, "last_page": 9}]}',
    "first_after_last": _reply(("Alpha", 5, 4), ("Beta", 6, 9)),
    "before_first_page": _reply(("Alpha", 0, 2), ("Beta", 6, 9)),
    "after_last_page": _reply(("Alpha", 1, 5), ("Beta", 18, 21)),
    "overlap": _reply(("Alpha", 1, 5), ("Beta", 5, 9)),
    "out_of_order": _reply(("Alpha", 10, 12), ("Beta", 1, 5)),
    "emoji_only": _reply(("\U0001F600", 1, 5), ("Beta", 6, 9)),
}


@pytest.mark.parametrize("case", sorted(_BAD))
def test_parse_sections_rejects(policy, case):
    with pytest.raises(SectionsInvalid):
        parse_sections(_BAD[case], policy, 20, 2, 4)


def _three() -> str:
    return _reply(("Basics", 1, 3), ("Protocols", 4, 6), ("Synchronization", 7, 8))


def test_propose_sections_uses_the_model_reply(model_ctx):
    ctx, snap, fake = model_ctx
    fake.reply = _three()
    out = propose_sections(ctx, snap, DECK_PAGES, 8)
    assert [(e.title, e.page_start, e.page_end) for e in out] == [
        ("Basics", 1, 3), ("Protocols", 4, 6), ("Synchronization", 7, 8)]
    assert "p1: Shared memory" in fake.users[0] and "Go, change the world" not in fake.users[0]


def test_propose_sections_falls_back_on_provider_error(model_ctx, caplog):
    ctx, snap, fake = model_ctx
    fake.error = ProviderError("provider is down", transient=False)
    with caplog.at_level(logging.WARNING, logger="tribunal.ingestion.sections"):
        assert propose_sections(ctx, snap, DECK_PAGES, 8) is None
    assert "outline model fallback" in caplog.text and "provider is down" in caplog.text


def test_propose_sections_falls_back_on_an_invalid_reply(model_ctx, caplog):
    ctx, snap, fake = model_ctx
    fake.reply = '{"sections": []}'
    with caplog.at_level(logging.WARNING, logger="tribunal.ingestion.sections"):
        assert propose_sections(ctx, snap, DECK_PAGES, 8) is None
    assert "outline model fallback" in caplog.text


def test_propose_sections_falls_back_on_an_unexpected_error(model_ctx, caplog):
    ctx, snap, fake = model_ctx
    fake.error = RuntimeError("usage missing from the reply")
    with caplog.at_level(logging.WARNING, logger="tribunal.ingestion.sections"):
        assert propose_sections(ctx, snap, DECK_PAGES, 8) is None
    assert "outline model fallback" in caplog.text and "usage missing" in caplog.text
