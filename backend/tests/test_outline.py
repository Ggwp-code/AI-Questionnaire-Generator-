from tribunal.ingestion.outline import OutlineEntry, build_outline, repeated_lines
from tribunal.runtime_config import OutlineConfig


def _cfg(**kw):
    base = dict(use_bookmarks=True, use_contents_page=False, use_headings=True, contents_search_pages=5, max_topics=40)
    return OutlineConfig(**{**base, **kw})


def test_outline_bookmarks():
    out = build_outline([("Trees", 1), ("Regression", 3)], {}, _cfg(), 4)
    assert [(e.title, e.page_start, e.page_end, e.source) for e in out] == [
        ("Trees", 1, 2, "bookmark"),
        ("Regression", 3, 4, "bookmark"),
    ]


def test_outline_headings():
    pages = {1: "1 Alpha Topic\ntext", 2: "more", 3: "2 Beta Topic\ntext"}
    out = build_outline([], pages, _cfg(), 3)
    assert [e.title for e in out] == ["1 Alpha Topic", "2 Beta Topic"]
    assert [(e.page_start, e.page_end) for e in out] == [(1, 2), (3, 3)]
    assert {e.source for e in out} == {"heading"}


def test_outline_none():
    assert build_outline([], {1: "plain prose here"}, _cfg(), 1) == []


def test_outline_max_topics():
    letters = "abcdefghijklmnopqrstuvwxyzABCD"  # headings differing only by digits count as a repeated line
    pages = {i: f"{i} Heading {letters[i - 1]}" for i in range(1, 31)}
    assert len(build_outline([], pages, _cfg(max_topics=5), 30)) == 5


def test_repeated_lines_need_more_than_half_of_at_least_four_pages():
    names = ["Alpha", "Beta", "Gamma", "Delta"]
    four = {n: f"Body {names[n - 1]}\nGo, change the world {n}" for n in range(1, 5)}
    assert repeated_lines(four) == {"go, change the world #"}
    assert repeated_lines({n: "Footer" for n in range(1, 4)}) == set()  # under four pages
    assert repeated_lines({1: "Footer", 2: "Footer", 3: "x", 4: "y"}) == set()  # exactly half


def test_headings_skip_repeated_lines():
    pages = {1: "1 Real Alpha\n1 Campus Motto", 2: "text\n1 Campus Motto",
             3: "2 Real Beta\n1 Campus Motto", 4: "text\n1 Campus Motto"}
    assert [e.title for e in build_outline([], pages, _cfg(), 4)] == ["1 Real Alpha", "2 Real Beta"]


def test_bookmarks_win_over_proposed():
    proposed = [OutlineEntry("Model A", 1, 4, "model")]
    assert build_outline([("Trees", 1)], {}, _cfg(), 4, proposed)[0].source == "bookmark"


def test_proposed_used_without_bookmarks():
    proposed = [OutlineEntry("Model A", 1, 2, "model"), OutlineEntry("Model B", 3, 4, "model")]
    assert build_outline([], {1: "1 Heading"}, _cfg(), 4, proposed) == proposed


def test_headings_when_proposed_is_none_or_empty():
    pages = {1: "1 Alpha Topic\ntext", 2: "more"}
    for proposed in (None, []):
        assert [e.source for e in build_outline([], pages, _cfg(), 2, proposed)] == ["heading"]
