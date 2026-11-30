from __future__ import annotations

import pytest

from bot.engine import DEFAULT_CHAR_LIMIT as LIMIT, split_text

LONG_RU = (
    "Дорогие друзья! Сегодня я хочу рассказать вам о нашем новом проекте. Мы долго готовились к этому дню, "
    "и наконец всё получилось. Спасибо каждому, кто помогал, поддерживал и верил в нас.\n\n"
    "Впереди много работы, но я уверен, что вместе мы справимся… Вопросы? Пишите!"
)


def words(chunks: list[str]) -> list[str]:
    return " ".join(chunks).split()


def test_short_text_is_one_chunk() -> None:
    assert split_text("Привет, мир!", "ru") == ["Привет, мир!"]


def test_all_text_kept_and_chunks_fit_limit() -> None:
    chunks = split_text(LONG_RU * 10, "ru")
    assert words(chunks) == (LONG_RU * 10).split()
    assert all(0 < len(c) <= LIMIT for c in chunks)


def test_prefers_sentence_boundaries() -> None:
    chunks = split_text(LONG_RU, "ru")
    assert all(c[-1] in ".!?…" for c in chunks)


def test_very_long_sentence_is_split_on_commas_then_words() -> None:
    sentence = ", ".join(["очень длинное перечисление разных вещей"] * 20) + "."
    chunks = split_text(sentence, "ru")
    assert len(chunks) > 1
    assert all(len(c) <= LIMIT for c in chunks)
    assert words(chunks) == sentence.split()

    no_punct = " ".join(["слово"] * 200)
    chunks = split_text(no_punct, "ru")
    assert all(len(c) <= LIMIT for c in chunks)
    assert words(chunks) == no_punct.split()


def test_absurdly_long_word_is_cut() -> None:
    chunks = split_text("а" * 500, "ru")
    assert all(len(c) <= LIMIT for c in chunks)
    assert "".join(chunks) == "а" * 500


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_empty(text: str) -> None:
    assert split_text(text, "ru") == []


def test_4000_chars_gives_reasonable_number_of_chunks() -> None:
    text = (LONG_RU + " ") * 16
    text = text[:4000]
    chunks = split_text(text, "ru")
    assert 30 <= len(chunks) <= 90          # one unit per sentence (short ones merged)


def test_cjk_uses_shorter_chunks() -> None:
    chunks = split_text("你好。" * 100, "zh")
    assert all(len(c) <= 80 for c in chunks) and len(chunks) > 3
