"""Tests for the markdown inline reader: model_atlas.cards.inline."""

from __future__ import annotations

from model_atlas.cards.inline import Piece, read_inline


def _read(card: str) -> tuple[str, tuple[Piece, ...]]:
    return read_inline(card, [(0, len(card))])


def _marks(card: str) -> list[tuple[str, tuple[str, ...]]]:
    text, pieces = _read(card)
    return [(text[p.span[0] : p.span[1]], p.emphasis) for p in pieces]


def _check_anchors(card: str, ranges: list[tuple[int, int]], parse: bool = True) -> str:
    text, pieces = read_inline(card, ranges, parse=parse)
    covered = 0
    for piece in pieces:
        assert card[piece.source[0] : piece.source[1]] == text[piece.span[0] : piece.span[1]]
        covered += piece.span[1] - piece.span[0]
    assert covered == len(text)
    return text


def test_strong_and_em_are_marks_not_characters() -> None:
    assert _marks("**bold** plain *em*") == [("bold", ("strong",)), (" plain ", ()), ("em", ("em",))]
    assert _marks("__bold__ _em_") == [("bold", ("strong",)), (" ", ()), ("em", ("em",))]
    assert _marks("***both***") == [("both", ("strong", "em"))]


def test_nested_emphasis_lists_the_outer_mark_first() -> None:
    assert _marks("**a *b* c**") == [("a ", ("strong",)), ("b", ("strong", "em")), (" c", ("strong",))]


def test_delimiters_that_find_no_partner_or_forbid_it_stay_characters() -> None:
    assert _read("2 * 3 * 4")[0] == "2 * 3 * 4"
    assert _read("snake_case_name")[0] == "snake_case_name"
    assert _read("**open")[0] == "**open"
    assert _read("a*")[0] == "a*"
    assert _read("*a **b")[0] == "*a **b"


def test_a_backslash_escape_drops_the_backslash_and_keeps_the_character() -> None:
    text, pieces = _read(r"\*not em\* ok")
    assert text == "*not em* ok"
    assert all(not p.emphasis for p in pieces)
    assert _read("trailing\\")[0] == "trailing\\"
    assert _read(r"\a")[0] == r"\a"


def test_code_is_kept_exactly_and_marks_nothing_inside() -> None:
    text, pieces = _read("run `a*b*c` now **x**")
    assert text == "run a*b*c now x"
    assert [(text[p.span[0] : p.span[1]], p.code) for p in pieces if p.code] == [("a*b*c", True)]
    assert _read("``a`b``")[0] == "a`b"
    assert _read("`unclosed")[0] == "`unclosed"


def test_a_link_shows_its_text_and_carries_its_target() -> None:
    text, pieces = _read("see [the **docs**](https://x.org/a_(b)) now")
    assert text == "see the docs now"
    assert [(text[p.span[0] : p.span[1]], p.href, p.emphasis) for p in pieces if p.href] == [
        ("the ", "https://x.org/a_(b)", ()),
        ("docs", "https://x.org/a_(b)", ("strong",)),
    ]
    assert all(not p.image for p in pieces)


def test_an_image_shows_its_alt_text_and_is_marked() -> None:
    text, pieces = _read("![logo](img/a.png) end")
    assert text == "logo end"
    assert [(p.href, p.image) for p in pieces if p.href] == [("img/a.png", True)]


def test_brackets_without_a_target_and_a_lone_bang_are_characters() -> None:
    assert _read("[a] and [b][c] and ! done")[0] == "[a] and [b][c] and ! done"
    assert _read("[never closed")[0] == "[never closed"


def test_every_piece_carries_its_exact_source_range() -> None:
    card = "- **Developed by:** [Meta](https://m.ai) `x` \\* *y* z"
    text = _check_anchors(card, [(2, len(card))])
    assert text == "Developed by: Meta x * y z"


def test_ranges_are_joined_by_a_newline_that_keeps_its_own_offset() -> None:
    card = "**bold\r\ntext** end"
    text = _check_anchors(card, [(0, 6), (8, 18)])
    assert text == "bold\ntext end"
    assert _marks("**bold\ntext** end") == [("bold\ntext", ("strong",)), (" end", ())]


def test_unparsed_reading_keeps_every_character_exactly() -> None:
    card = "**a** `b`\n# c\n"
    assert _check_anchors(card, [(0, 9), (10, 13)], parse=False) == "**a** `b`\n# c"


def test_empty_input_has_no_text_and_no_pieces() -> None:
    assert read_inline("abc", []) == ("", ())
    assert read_inline("abc", [(1, 1)]) == ("", ())


def test_pathological_nesting_does_not_exhaust_the_stack() -> None:
    card = "*a " * 400 + "b" + " a*" * 400
    text = _check_anchors(card, [(0, len(card))])
    assert "b" in text
    assert _check_anchors("[" * 500 + "x" + "](u)", [(0, 506)]) != ""
