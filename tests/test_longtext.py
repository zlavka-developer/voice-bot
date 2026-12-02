from __future__ import annotations

from bot.longtext import LONG_MESSAGE, TELEGRAM_LIMIT, join_pieces, may_continue, split_parts, telegram_length


def test_length_is_counted_as_telegram_counts_it() -> None:
    assert telegram_length("Привет") == 6
    assert telegram_length("ok 😀") == 5              # an emoji takes two units


def test_only_a_long_message_can_be_a_piece_of_a_cut_text() -> None:
    assert not may_continue("Короткий текст.")
    assert not may_continue("а" * (LONG_MESSAGE - 1))
    assert may_continue("а" * LONG_MESSAGE) and may_continue("а" * TELEGRAM_LIMIT)


def test_pieces_cut_at_a_space_are_joined_with_one() -> None:
    assert join_pieces(["Первое предложение.", "Второе предложение."]) == "Первое предложение. Второе предложение."
    assert join_pieces(["слово", "другое"]) == "слово другое"
    assert join_pieces(["  один  ", "", "два\n"]) == "один два"
    assert join_pieces(["один"]) == "один" and join_pieces([]) == ""


def test_piece_cut_inside_a_word_is_joined_without_a_space() -> None:
    head = "а" * (TELEGRAM_LIMIT - 4) + " сло"        # exactly 4096 characters: no space to cut at
    assert telegram_length(head) == TELEGRAM_LIMIT
    assert join_pieces([head, "во и дальше"]).endswith(" слово и дальше")
    assert join_pieces([head, "Новое предложение."]).endswith(" сло Новое предложение.")   # a capital starts a word
    assert join_pieces([head[:-1], "во"]).endswith(" сл во")       # a shorter piece was cut at a space


def test_text_within_the_limit_is_one_part() -> None:
    assert split_parts("  Короткий текст.  ", 100) == ["Короткий текст."]
    assert split_parts("", 100) == [] and split_parts("   ", 100) == []


def test_long_text_is_cut_into_even_parts_at_paragraph_ends() -> None:
    paragraphs = [f"Абзац {n}. " + "Слова идут одно за другим. " * 9 for n in range(1, 13)]   # ~250 chars each
    text = "\n\n".join(p.strip() for p in paragraphs)
    parts = split_parts(text, 1000)
    assert len(parts) == 4
    assert all(700 <= len(p) <= 1100 for p in parts)               # even, none much over the limit
    assert all(p.startswith("Абзац") and p.endswith(".") for p in parts)
    assert "\n\n".join(parts) == text                              # nothing lost


def test_without_paragraphs_the_cut_is_at_a_sentence_end() -> None:
    text = "Первое предложение довольно длинное. " * 60
    parts = split_parts(text, 500)
    assert len(parts) >= 4 and all(p.endswith(".") and p.startswith("Первое") for p in parts)
    assert " ".join(parts) == text.strip()


def test_text_with_no_good_place_is_still_cut() -> None:
    parts = split_parts("а" * 2500, 1000)
    assert len(parts) == 3 and "".join(parts) == "а" * 2500
    assert all(len(p) <= 1100 for p in parts)
