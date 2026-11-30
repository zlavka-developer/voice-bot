from __future__ import annotations

from pathlib import Path

import pytest

from bot.stress import Accentuator, merge_user_marks, respell, strip_marks, to_model_form


@pytest.mark.parametrize(
    ("marked", "spoken"),
    [
        ("вод+а", "вада"),                    # unstressed "о" is written the way it sounds
        ("хорош+о", "харашо"),                # ... and the stressed one stays
        ("молок+о", "малако"),
        ("г+ород", "горад"),
        ("город+а", "гарада"),
        ("з+амок", "замак"),
        ("зам+ок", "замок"),
        ("Он+а", "Ана"),                      # capital letters are kept
        ("костёр", "кастёр"),                 # "ё" is always stressed
        ("ещё", "ещё"),
        ("клон+ированного", "кланираванного"),   # "-ого" / "-его" keep their spelling: "г" is read [v] there
        ("н+ового", "нового"),
        ("большог+о", "бальшого"),
        ("с+инего,", "синего,"),
        ("+этого", "этого"),
        ("мн+ого", "много"),
        ("ег+о", "его"),
        ("р+адио", "радио"),                  # final "о" after a vowel really is [o]
        ("кака+о", "какао"),
        ("в+идео,", "видео,"),
        ("кт+о-то", "кто-то"),                # hyphenated parts are separate words
        ("по-хор+ошему", "по-харошему"),
        ("по", "по"),                         # one vowel: nothing to decide
        ("но", "но"),
        ("договор", "договор"),               # stress unknown: leave the word alone
        ("хорош+о!", "харашо!"),              # punctuation survives
        ("«Молок+о»,", "«Малако»,"),
        ("hello", "hello"),
        ("2024", "2024"),
    ],
)
def test_respelling(marked: str, spoken: str) -> None:
    assert to_model_form(marked) == spoken


def test_no_mark_is_ever_left_in_the_text() -> None:
    spoken = respell("Он+а взял+а т+орты, закр+ыла зам+ок +и ушл+а дом+ой — хорош+о!")
    assert "+" not in spoken and "́" not in spoken
    assert spoken == "Ана взяла торты, закрыла замок и ушла дамой — харашо!"


def test_hand_written_marks_win() -> None:
    original = "Он закрыл з+амок и за́мок, а потом замок."
    auto = "Он закр+ыл зам+ок +и зам+ок, +а пот+ом зам+ок."
    merged = merge_user_marks(original, auto)
    assert merged.split()[2] == "з+амок" and merged.split()[4] == "з+амок,"   # both forms of hand marks kept
    assert merged.split()[7] == "зам+ок."                                      # the unmarked one is automatic
    assert respell(merged) == "Он закрыл замак и замак, а патом замок."


def test_marks_are_stripped_cleanly() -> None:
    assert strip_marks("з+амок и за́мок") == "замок и замок"
    assert strip_marks("2+2 = 4") == "2+2 = 4"                                 # not a stress mark
    assert to_model_form("за+мок") == "замок"                                  # misplaced "+" is not read aloud


def test_changed_tokenization_falls_back_to_automatic() -> None:
    assert merge_user_marks("раз два", "р+аз дв+а тр+и") == "р+аз дв+а тр+и"


class _Boom:
    def process_all(self, text: str) -> str:
        raise RuntimeError("model missing")


def test_failure_speaks_text_as_written(tmp_path: Path) -> None:
    acc = Accentuator(tmp_path)
    acc._model = _Boom()
    assert acc.mark("Вод+а холодная") == "Вода холодная"


def test_non_russian_text_is_untouched(tmp_path: Path) -> None:
    acc = Accentuator(tmp_path)
    acc._model = _Boom()                                                       # must not even be called
    assert acc.mark("Hello, world +1") == "Hello, world +1"


MODELS = Path(__file__).parent.parent / ".models" / "ruaccent"


@pytest.mark.skipif(not (MODELS / "nn").is_dir(), reason="RUAccent models not downloaded")
def test_real_accentuator() -> None:
    acc = Accentuator(MODELS)
    assert acc.mark("Вода в реке была холодная, но ребята все равно купались.") == (
        "Вада в реке была халодная, но ребята всё равно купались."
    )
    assert acc.mark("Я закрыл замок на замок.") == "Я закрыл замок на замок."
    assert acc.mark("Старинный замок стоит на горе.").startswith("Старинный замак стаит")
    assert acc.mark("Он сказал з+амок.") == "Он сказал замак."
