from __future__ import annotations

from pathlib import Path

import pytest

from bot.stress import Accentuator, strip_marks


def test_stress_hints_are_never_read_aloud() -> None:
    assert strip_marks("з+амок и за́мок") == "замок и замок"
    assert strip_marks("за+мок") == "замок"
    assert strip_marks("+Это") == "Это"
    assert strip_marks("2+2 = 4") == "2+2 = 4"           # not a stress hint


class _FakeRuaccent:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def process_yo(self, text: str) -> str:
        self.calls.append(text)
        return text.replace("еще", "ещё").replace("все ", "всё ")


class _Boom:
    def process_yo(self, text: str) -> str:
        raise RuntimeError("model missing")


def test_yo_is_restored_and_nothing_else_changes(tmp_path: Path) -> None:
    acc = Accentuator(tmp_path)
    acc._model = _FakeRuaccent()
    assert acc.mark("Вода еще холодная, все хорошо.") == "Вода ещё холодная, всё хорошо."
    assert acc.mark("Он сказал з+амок.") == "Он сказал замок."
    assert acc._model.calls[-1] == "Он сказал замок."      # hints are removed before the model sees the text


def test_failure_speaks_text_as_written(tmp_path: Path) -> None:
    acc = Accentuator(tmp_path)
    acc._model = _Boom()
    assert acc.mark("Вод+а холодная") == "Вода холодная"


def test_non_russian_text_is_untouched(tmp_path: Path) -> None:
    acc = Accentuator(tmp_path)
    acc._model = _Boom()                                     # must not even be called
    assert acc.mark("Hello, world +1") == "Hello, world +1"


MODELS = Path(__file__).parent.parent / ".models" / "ruaccent"


@pytest.mark.skipif(not (MODELS / "nn").is_dir(), reason="RUAccent models not downloaded")
def test_real_model_only_restores_yo() -> None:
    acc = Accentuator(MODELS)
    text = "Санки, которые стоят на горке, еще не съехали. Книга на столе, лампа на проводе."
    assert acc.mark(text) == "Санки, которые стоят на горке, ещё не съехали. Книга на столе, лампа на проводе."
    assert acc.mark("Все хорошо, мы все пришли.") == "Всё хорошо, мы все пришли."
