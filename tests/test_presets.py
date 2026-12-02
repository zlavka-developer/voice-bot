"""Ready-made voices: the catalogue, choosing one, and going back to one's own voice."""

from __future__ import annotations

from pathlib import Path

import pytest
from aiogram.methods import AnswerCallbackQuery, SendAudio, SendDocument, SendMessage

from bot import presets
from bot.config import Settings
from bot.engine import EngineError, VoiceEngine

from .test_flow import USER_ID, FakeEngine, Harness, clone


def test_catalogue_lists_only_voices_whose_recording_is_there(voice_catalog: Path) -> None:
    assert [v.id for v in presets.catalog()] == ["maxim", "artem"]
    maxim = presets.get("maxim")
    assert (maxim.name, maxim.about, maxim.pitch_samples) == ("Максим", "низкий и спокойный", (100.0, 102.0, 98.0))
    assert maxim.wav == voice_catalog / "maxim.wav" and maxim.preview.is_file()
    assert presets.get("ghost") is None and presets.get("") is None
    assert presets.by_wav(voice_catalog / "maxim.wav") is maxim
    assert presets.by_wav(voice_catalog.parent / "maxim.wav") is None      # some other file with that name


def test_broken_catalogue_means_no_voices(voice_catalog: Path) -> None:
    (voice_catalog / "voices.json").write_text("{ not json")
    presets.catalog.cache_clear()
    assert presets.catalog() == ()


async def test_engine_remembers_the_chosen_voice(voice_catalog: Path, tmp_path: Path) -> None:
    engine = VoiceEngine(voices_dir=tmp_path / "voices", models_dir=tmp_path / "models")
    assert not engine.has_voice(USER_ID) and engine.selected_preset(USER_ID) is None

    assert engine.select_preset(USER_ID, "maxim").name == "Максим"
    assert engine.has_voice(USER_ID) and not engine.has_own_voice(USER_ID)
    assert engine._voice_path(USER_ID) == voice_catalog / "maxim.wav"
    with pytest.raises(EngineError):
        engine.select_preset(USER_ID, "ghost")
    assert engine.selected_preset(USER_ID).id == "maxim"                    # a wrong id changes nothing
    assert not engine.select_own(USER_ID)                                   # nothing of their own to go back to

    again = VoiceEngine(voices_dir=tmp_path / "voices", models_dir=tmp_path / "models")
    assert again.selected_preset(USER_ID).id == "maxim"                     # survives a restart

    own = again._own_path(USER_ID)
    own.write_bytes(b"cloned voice")
    assert again._voice_path(USER_ID) == voice_catalog / "maxim.wav"        # the choice still wins
    assert again.select_own(USER_ID) and again._voice_path(USER_ID) == own
    again.select_preset(USER_ID, "artem")
    assert again.delete_voice(USER_ID) and not again.has_voice(USER_ID) and not own.exists()
    assert not again.delete_voice(USER_ID)


async def test_a_voice_that_left_the_catalogue_is_not_used(voice_catalog: Path, tmp_path: Path) -> None:
    engine = VoiceEngine(voices_dir=tmp_path / "voices", models_dir=tmp_path / "models")
    engine.select_preset(USER_ID, "artem")
    (voice_catalog / "artem.wav").unlink()
    presets.catalog.cache_clear()
    assert engine.selected_preset(USER_ID) is None and not engine.has_voice(USER_ID)


# --------------------------------------------------------------------------- in the chat


@pytest.fixture
def h(voice_catalog: Path, tmp_path: Path, tts_wav: Path) -> Harness:
    return Harness(Settings(telegram_token="42:TEST", data_dir=tmp_path / "data"), FakeEngine(tts_wav))


def keyboard(message: SendMessage | SendAudio) -> list[list[tuple[str, str | None]]]:
    return [[(b.text, b.callback_data or (b.web_app.url if b.web_app else None)) for b in row]
            for row in message.reply_markup.inline_keyboard]


async def test_voices_are_listed_heard_and_chosen_in_the_chat(h: Harness) -> None:
    await h.send_text("/voices")
    menu = h.tg.of(SendMessage)[-1]
    assert "Максим" in menu.text and "низкий и спокойный" in menu.text and "Артём" in menu.text
    assert keyboard(menu) == [
        [("Максим", "voice:play:maxim"), ("Выбрать", "voice:pick:maxim")],
        [("Артём", "voice:play:artem"), ("Выбрать", "voice:pick:artem")],
    ]

    await h.press("voice:play:artem")
    [sample] = h.tg.of(SendAudio)
    assert sample.audio.path.name == "artem.mp3" and "Артём" in sample.caption
    assert keyboard(sample) == [[("Выбрать", "voice:pick:artem")]]

    await h.press("voice:pick:artem")
    assert "Выбран голос" in h.tg.last_text() and "Артём" in h.tg.last_text()
    assert h.engine.selected == {USER_ID: "artem"}

    await h.send_text("Привет. Это готовый голос.")                         # no cloning needed
    assert h.engine.synth_calls == [(USER_ID, "Привет. Это готовый голос.")] and h.tg.of(SendDocument)
    await h.send_text("/voice")
    assert "готовым голосом «Артём»" in h.tg.last_text()


async def test_own_voice_can_be_chosen_back(h: Harness, video_with_audio: Path) -> None:
    await h.press("voice:pick:own")
    assert h.tg.of(AnswerCallbackQuery)[-1].show_alert                       # nothing cloned yet
    await clone(h, video_with_audio)
    await h.press("voice:pick:maxim")
    await h.send_text("/voices")
    menu = h.tg.of(SendMessage)[-1]
    assert keyboard(menu)[-1] == [("Мой голос", "voice:pick:own")] and "Сейчас выбран: <b>Максим</b>" in menu.text
    await h.press("voice:pick:own")
    assert "вашим" in h.tg.last_text() and h.engine.selected == {}
    await h.press("voice:pick:maxim")
    await clone(h, video_with_audio)                                         # a new clone takes over
    assert h.engine.selected == {}


async def test_mini_app_button_appears_when_the_bot_has_an_address(voice_catalog: Path, tmp_path: Path, tts_wav: Path) -> None:
    settings = Settings(telegram_token="42:TEST", data_dir=tmp_path / "data", webapp_url="https://voices.example")
    h = Harness(settings, FakeEngine(tts_wav))
    await h.send_text("/voices")
    assert keyboard(h.tg.of(SendMessage)[-1])[-1] == [("Открыть с прослушкой", "https://voices.example")]


async def test_unknown_voice_button_is_harmless(h: Harness) -> None:
    await h.press("voice:pick:ghost")
    assert h.tg.of(AnswerCallbackQuery)[-1].show_alert and h.engine.selected == {}
    await h.press("voice:play:ghost")
    assert not h.tg.of(SendAudio)


def test_voices_shipped_with_the_bot_are_complete() -> None:
    import soundfile as sf

    presets.catalog.cache_clear()
    voices = presets.catalog()
    assert [v.name for v in voices] == ["Максим", "Виктор", "Артём", "Даниил", "Кирилл"]
    assert len({v.id for v in voices}) == 5
    for voice in voices:
        info = sf.info(str(voice.wav))
        assert (info.samplerate, info.channels) == (24000, 1) and 5.0 <= info.duration <= 10.5, voice.id
        assert voice.preview.is_file() and 50_000 < voice.preview.stat().st_size < 300_000, voice.id
        assert voice.about and len(voice.text) > 40 and voice.text[-1] in ".!?", voice.id
        assert 0.8 <= voice.speed <= 1.0 and len(voice.pitch_samples) == 3, voice.id
        assert all(70 < hz < 200 for hz in voice.pitch_samples), voice.id        # male voices
