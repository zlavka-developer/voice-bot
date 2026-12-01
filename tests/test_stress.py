from __future__ import annotations

from pathlib import Path

import pytest

from bot.stress import Accentuator, merge_user_marks, plus_form, strip_marks


def test_mark_forms() -> None:
    assert plus_form("за́мок и замо́к") == "з+амок и зам+ок"
    assert strip_marks("з+амок и за́мок") == "замок и замок"
    assert strip_marks("2+2 = 4") == "2+2 = 4"           # not a stress mark


def test_hand_written_marks_win() -> None:
    original = "Он закрыл з+амок и замо́к, а потом замок."
    auto = "Он закр+ыл зам+ок +и з+амок, +а пот+ом зам+ок."
    merged = merge_user_marks(original, auto)
    assert merged == "Он закр+ыл з+амок +и зам+ок, +а пот+ом зам+ок."


def test_changed_tokenization_falls_back_to_automatic() -> None:
    assert merge_user_marks("раз два", "р+аз дв+а тр+и") == "р+аз дв+а тр+и"


class _FakeRuaccent:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def process_all(self, text: str) -> str:
        self.calls.append(text)
        return text.replace("вода", "вод+а").replace("еще", "ещё").replace("замок", "зам+ок")


class _Boom:
    def process_all(self, text: str) -> str:
        raise RuntimeError("model missing")


def test_marks_are_added_and_user_marks_kept(tmp_path: Path) -> None:
    acc = Accentuator(tmp_path)
    acc._model = _FakeRuaccent()
    assert acc.mark("вода еще холодная") == "вод+а ещё холодная"
    assert acc.mark("старый з+амок и новый замок") == "старый з+амок и новый зам+ок"
    assert acc._model.calls[-1] == "старый замок и новый замок"       # the accentuator sees clean text


def test_failure_keeps_the_authors_marks(tmp_path: Path) -> None:
    acc = Accentuator(tmp_path)
    acc._model = _Boom()
    assert acc.mark("вода́ холодная") == "вод+а холодная"


def test_non_russian_text_is_untouched(tmp_path: Path) -> None:
    acc = Accentuator(tmp_path)
    acc._model = _Boom()                                     # must not even be called
    assert acc.mark("Hello, world +1") == "Hello, world +1"


MODELS = Path(__file__).parent.parent / ".models" / "ruaccent"


@pytest.mark.skipif(not (MODELS / "nn").is_dir(), reason="RUAccent models not downloaded")
def test_real_accentuator() -> None:
    acc = Accentuator(MODELS)
    marked = acc.mark("Вода в реке была холодная, но ребята все равно купались.")
    assert "Вод+а" in marked and "хол+одная" in marked and "всё" in strip_marks(marked) and "куп+ались" in marked
    assert "з+амок" in acc.mark("Старинный замок стоит на горе.")
    assert "зам+ок" in acc.mark("Я закрыл дверь на замок.")
    assert "з+амок" in acc.mark("Я закрыл дверь на з+амок.")           # the author's word is final
