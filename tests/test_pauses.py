from __future__ import annotations

import numpy as np
import pytest

from bot.pauses import (
    CUT_OFF_END_DB,
    PauseInsert,
    PauseSettings,
    TimedWord,
    Unit,
    drop_trailing_sound,
    end_level_db,
    ends_abruptly,
    enforce_pauses,
    inserts_inside_words,
    listening_check,
    match_ratio,
    measure_pauses,
    plan_pauses,
    silence_inside_words,
    soften_end,
    split_units,
    tokenize,
    trim_silence,
)

SR = 24000
SETTINGS = PauseSettings(comma=0.24, sentence=0.5, ellipsis=0.7, paragraph=0.9)


# --------------------------------------------------------------------------- text


def kinds(text: str) -> list[str]:
    return [t.pause_kind for t in tokenize(text)]


def test_tokenize_marks_punctuation() -> None:
    assert kinds("Привет, мир! Как дела… хорошо; да: нет") == ["comma", "sentence", "", "ellipsis", "comma", "comma", ""]


def test_tokenize_dash_and_hyphen() -> None:
    assert kinds("Москва — столица России") == ["comma", "", ""]      # pause at the dash
    assert kinds("кто-то что-нибудь сказал") == ["", "", ""]          # hyphenated words are single words
    assert [t.norm for t in tokenize("кто-то сказал")] == ["ктото", "сказал"]


def test_tokenize_quotes_and_end_of_unit() -> None:
    assert kinds("Он сказал: «Привет», и ушёл.") == ["", "comma", "comma", "", ""]   # final mark belongs to the unit
    assert kinds("Что... правда?") == ["ellipsis", ""]


def test_units_are_sentences_with_their_pauses() -> None:
    text = "Первое длинное предложение для проверки. А это второе, тоже достаточно длинное? И третье, чтобы наконец закончить!"
    units = split_units(text)
    assert [u.pause_kind for u in units] == ["sentence", "sentence", ""]
    assert units[0].text == "Первое длинное предложение для проверки."
    assert " ".join(u.text for u in units) == text


def test_paragraph_break_and_ellipsis() -> None:
    units = split_units("Вот такое длинное первое предложение абзаца…  И ещё одно длинное предложение.\n\nНовый абзац начинается с этого предложения.")
    assert [u.pause_kind for u in units] == ["ellipsis", "paragraph", ""]


def test_only_tiny_sentences_are_merged_with_a_neighbour() -> None:
    units = split_units("Да. Нет. Это уже достаточно длинное предложение, чтобы стоять отдельно от остальных.")
    assert units[0].text.startswith("Да. Нет.") and all(len(u.text) >= 12 for u in units)
    units = split_units("Книга на столе. Лампа на проводе. Привет! Это видео про статику.")
    assert [u.text for u in units] == ["Книга на столе.", "Лампа на проводе.", "Привет! Это видео про статику."]


def test_long_sentence_is_cut_at_commas() -> None:
    sentence = ", ".join(["очень длинное перечисление разных вещей"] * 12) + "."
    units = split_units(sentence + " Следующее обычное предложение для проверки.", limit=200)
    assert all(len(u.text) <= 200 for u in units)
    assert [u.pause_kind for u in units[:-2]] == ["comma"] * (len(units) - 2)
    assert units[-2].pause_kind == "sentence" and units[-1].pause_kind == ""
    assert " ".join(u.text for u in units).split() == (sentence + " Следующее обычное предложение для проверки.").split()


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_empty_text(text: str) -> None:
    assert split_units(text) == []


def test_single_word() -> None:
    assert split_units("Привет") == [Unit("Привет", "")]


# --------------------------------------------------------------------------- audio


def speech(words: list[str], gaps: list[float], word_len: float = 0.3) -> tuple[np.ndarray, list[TimedWord]]:
    """Synthetic 'speech': a tone burst per word, ``gaps[i]`` seconds of silence after word i."""
    rng = np.random.default_rng(0)
    parts, timed, t = [np.zeros(int(0.1 * SR), np.float32)], [], 0.1
    for i, word in enumerate(words):
        n = int(word_len * SR)
        burst = 0.3 * np.sin(2 * np.pi * (180 + 40 * i) * np.arange(n) / SR).astype(np.float32)
        burst += 0.01 * rng.standard_normal(n).astype(np.float32)
        parts.append(burst)
        timed.append(TimedWord(t, t + word_len, " " + word))
        t += word_len
        gap = gaps[i] if i < len(gaps) else 0.0
        parts.append(np.zeros(int(gap * SR), np.float32))
        t += gap
    parts.append(np.zeros(int(0.1 * SR), np.float32))
    return np.concatenate(parts), timed


def pauses_of(wav: np.ndarray, text: str, timed: list[TimedWord]) -> list[tuple[str, float]]:
    return measure_pauses(wav, SR, text, timed)


def shifted(timed: list[TimedWord], wav_before: np.ndarray, wav_after: np.ndarray, text: str) -> list[TimedWord]:
    """Word timings after pauses were inserted (re-derived from the audio energy)."""
    env = np.abs(wav_after) > 0.05
    edges = np.flatnonzero(np.diff(env.astype(np.int8)))
    starts = [0] + [int(e) for e in edges]
    # bursts are separated by silence >= 10 ms: group loud samples into words
    loud = np.flatnonzero(env)
    groups, begin, prev = [], loud[0], loud[0]
    for s in loud[1:]:
        if s - prev > 0.01 * SR:
            groups.append((begin, prev)); begin = s
        prev = s
    groups.append((begin, prev))
    assert len(groups) == len(timed), (len(groups), len(timed), starts[:3])
    return [TimedWord(a / SR, b / SR, w.text) for (a, b), w in zip(groups, timed)]


def test_rushed_commas_and_full_stops_get_pauses() -> None:
    text = "раз, два три. четыре пять, шесть"
    words = ["раз", "два", "три", "четыре", "пять", "шесть"]
    wav, timed = speech(words, gaps=[0.02, 0.02, 0.02, 0.02, 0.02])       # no real pauses anywhere
    before = pauses_of(wav, text, timed)
    assert [k for k, _ in before] == ["comma", "sentence", "comma"] and all(sec < 0.06 for _, sec in before)

    out, stats = enforce_pauses(wav, SR, text, timed, SETTINGS)
    assert stats["marks"] == 3 and stats["located"] == 3 and stats["extended"] == 3
    after = pauses_of(out, text, shifted(timed, wav, out, text))
    assert after[0][1] >= 0.23 and after[1][1] >= 0.49 and after[2][1] >= 0.23
    added = (len(out) - len(wav)) / SR
    assert added == pytest.approx(stats["added_s"], abs=0.02)
    assert 0.85 < added < 1.0                                               # 0.24 + 0.5 + 0.24 minus what was there


def test_existing_long_pauses_are_left_alone() -> None:
    text = "раз, два три. четыре"
    wav, timed = speech(["раз", "два", "три", "четыре"], gaps=[0.4, 0.02, 0.8])
    out, stats = enforce_pauses(wav, SR, text, timed, SETTINGS)
    assert stats["extended"] == 0 and len(out) == len(wav)


def test_short_pause_is_topped_up_not_doubled() -> None:
    text = "раз, два"
    wav, timed = speech(["раз", "два"], gaps=[0.1])
    out, stats = enforce_pauses(wav, SR, text, timed, SETTINGS)
    assert (len(out) - len(wav)) / SR == pytest.approx(0.24 - 0.1, abs=0.03)


def test_words_without_punctuation_are_untouched() -> None:
    wav, timed = speech(["раз", "два", "три"], gaps=[0.02, 0.02])
    out, stats = enforce_pauses(wav, SR, "раз два три", timed, SETTINGS)
    assert stats["marks"] == 0 and np.array_equal(out, wav)


def test_cut_through_continuous_sound_does_not_click() -> None:
    text = "раз, два"
    wav, timed = speech(["раз", "два"], gaps=[0.0])                         # words fused together
    out, stats = enforce_pauses(wav, SR, text, timed, SETTINGS)
    assert stats["extended"] == 1
    silent = np.flatnonzero(np.abs(out) == 0.0)
    inside = silent[(silent > 0.15 * SR) & (silent < len(out) - 0.15 * SR)]
    start, end = inside[0], inside[-1]
    assert (end - start) / SR >= 0.22
    # faded edges: the samples right next to the inserted silence are near zero
    assert abs(out[start - 1]) < 0.05 and abs(out[end + 1]) < 0.05


def test_transcript_mismatch_is_tolerated() -> None:
    text = "раз, два три, четыре"
    wav, timed = speech(["раз", "два", "тры", "четыре"], gaps=[0.02, 0.02, 0.02])   # third word misheard
    out, stats = enforce_pauses(wav, SR, text, timed, SETTINGS)
    assert stats["marks"] == 2 and stats["located"] == 1 and stats["extended"] == 1
    assert match_ratio(tokenize(text), timed) == pytest.approx(0.75)


def test_no_words_no_change() -> None:
    wav, _ = speech(["раз", "два"], gaps=[0.02])
    out, stats = enforce_pauses(wav, SR, "раз, два", [], SETTINGS)
    assert np.array_equal(out, wav) and stats["located"] == 0


def test_trim_silence() -> None:
    wav, _ = speech(["раз"], gaps=[])
    padded = np.concatenate([np.zeros(SR, np.float32), wav, np.zeros(SR, np.float32)])
    trimmed = trim_silence(padded, SR)
    assert 0.3 <= len(trimmed) / SR <= 0.52
    assert np.max(np.abs(trimmed)) > 0.2
    assert np.array_equal(trim_silence(np.zeros(SR, np.float32), SR), np.zeros(SR, np.float32))


def test_inserted_pauses_carry_room_tone_not_digital_silence() -> None:
    from bot.pauses import room_tone

    rng = np.random.default_rng(1)
    wav, timed = speech(["раз", "два", "три"], gaps=[0.02, 0.02])
    wav = wav + 0.003 * rng.standard_normal(len(wav)).astype(np.float32)   # faint room background
    out, stats = enforce_pauses(wav, SR, "раз, два три", timed, SETTINGS)
    assert stats["extended"] == 1
    hop = int(0.01 * SR)
    frames = out[: len(out) // hop * hop].reshape(-1, hop)
    rms = np.sqrt((frames**2).mean(1))
    assert (rms < 1e-4).sum() == 0                                         # no dropouts anywhere
    floor = np.sqrt(np.mean((0.003 * rng.standard_normal(SR)) ** 2))
    quiet = rms[rms < 0.02]
    assert 0.5 * floor < np.median(quiet) < 2.0 * floor                    # pauses sound like the room

    tone = room_tone(wav, SR, SR // 2)
    assert len(tone) == SR // 2 and abs(tone[0]) < 1e-3 and abs(tone[-1]) < 1e-3   # faded ends: no click
    assert np.array_equal(room_tone(np.zeros(SR, np.float32), SR, 100), np.zeros(100, np.float32))


def test_listening_check() -> None:
    text = "Статика — это про вещи, которые не двигаются."
    assert listening_check(text, "Статика это про вещи которые не двигаются")["ok"]
    clipped = listening_check(text, "татика это про вещи которые не двигаются")
    assert not clipped["first"] and not clipped["ok"]              # first sound lost
    cut = listening_check(text, "Статика это про вещи которые не")
    assert not cut["last"] and not cut["ok"]                       # ending cut off
    repeated = listening_check(text, "Статика это это это про вещи которые не двигаются")
    assert repeated["extra"] == 2 and not repeated["ok"]           # a word repeated
    assert not listening_check(text, "совсем другие слова здесь звучат сейчас")["ok"]
    assert listening_check("Да.", "нет")["ok"]                     # too short to judge
    edge = "А это уже второй абзац, и перед ним пауза."
    assert listening_check(edge, "это уже второй абзац и перед ним пауза")["ok"]   # a dropped "а" is not a defect


def test_soft_sounds_at_the_edges_survive_trimming() -> None:
    wav, _ = speech(["раз"], gaps=[])
    soft = 0.012 * np.random.default_rng(3).standard_normal(int(0.12 * SR)).astype(np.float32)   # a quiet "с"
    padded = np.concatenate([np.zeros(SR // 2, np.float32), soft, wav[int(0.1 * SR):], np.zeros(SR // 2, np.float32)])
    trimmed = trim_silence(padded, SR)
    lost = len(padded) - SR - len(trimmed)
    assert lost < 0.03 * SR                                        # the soft onset is still there


def test_precise_boundaries_keep_the_cut_between_the_words() -> None:
    text = "раз, два"
    wav, timed = speech(["раз", "два"], gaps=[0.0])                # fused words: the cut goes through sound
    out, stats = enforce_pauses(wav, SR, text, timed, SETTINGS, boundary_slack=0.02)
    assert stats["extended"] == 1
    silent = np.flatnonzero(np.abs(out) < 1e-6)
    inside = silent[(silent > 0.15 * SR) & (silent < len(out) - 0.15 * SR)]
    boundary = timed[0].end
    assert abs(inside[0] / SR - boundary) <= 0.04                  # within the allowed slack of the boundary


def test_dead_silent_edges_get_the_background_of_the_clip() -> None:
    from bot.pauses import fill_edges

    rng = np.random.default_rng(3)
    background = rng.normal(0, 0.004, SR).astype(np.float32)          # the room of the recording
    t = np.arange(SR) / SR
    voice = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32) + background
    # speech, a pause with the room in it, speech again — between 0.1 s of dead silence at the edges
    clip = np.concatenate([np.zeros(2400, np.float32), voice, background[:12000], voice, np.zeros(2400, np.float32)])
    filled = fill_edges(clip, SR)
    assert len(filled) == len(clip)
    room = float(np.sqrt(np.mean(background**2)))
    for edge in (filled[600:1800], filled[-1800:-600]):
        assert 0.4 * room < float(np.sqrt(np.mean(edge**2))) < 2.5 * room
    assert np.array_equal(filled[2400:-2400], clip[2400:-2400])       # the speech is untouched

    quiet_room = np.concatenate([background[:2400], voice, background[:2400]])
    assert np.array_equal(fill_edges(quiet_room, SR), quiet_room)     # edges that already have the room stay
    assert np.array_equal(fill_edges(np.zeros(0, np.float32), SR), np.zeros(0, np.float32))


def _talk(seconds: float, room: np.ndarray, pauses: bool, seed: int = 0) -> np.ndarray:
    """Speech-like sound over a room background: bursts of a tone, with or without gaps."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    voiced = (0.3 * np.sin(2 * np.pi * 170 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)
    if pauses:
        voiced *= (np.modf(t / 1.5)[0] < 0.8)                         # 0.3 s of pause every 1.5 s
    return voiced + np.resize(room, n)


def test_room_is_measured_from_the_pauses_of_the_reference() -> None:
    from bot.pauses import Room, measure_room, room_tone, speech_level, rms_envelope

    rng = np.random.default_rng(5)
    quiet_room = rng.normal(0, 0.002, 3 * SR).astype(np.float32)       # about 40 dB below the voice
    reference = _talk(6.0, quiet_room, pauses=True)
    room = measure_room(reference, SR)
    assert isinstance(room, Room) and -46 < room.level_db < -36

    # A sentence without a single pause: its own quietest frames are speech, not the room.
    sentence = _talk(2.0, quiet_room, pauses=False)
    level = speech_level(rms_envelope(sentence, SR))
    with_room = room_tone(sentence, SR, SR // 2, room=room)
    guessed = room_tone(sentence, SR, SR // 2)
    in_db = lambda x: 20 * np.log10(float(np.sqrt(np.mean(x**2))) / level)  # noqa: E731
    assert -46 < in_db(with_room) < -36                                # the pause sounds like the room
    assert in_db(guessed) <= -29.9                                     # and even a bad guess is capped

    noisy = _talk(6.0, rng.normal(0, 0.05, 3 * SR).astype(np.float32), pauses=True)
    assert measure_room(noisy, SR).level_db == -30.0                   # a loud background is not reproduced in full
    assert measure_room(np.zeros(SR, np.float32), SR) is None
    gated = measure_room(_talk(6.0, np.zeros(SR, np.float32), pauses=True), SR)   # dead-silent pauses
    assert not room_tone(sentence, SR, 2400, room=gated).any()         # stay dead silent
    padded = np.concatenate([reference, np.zeros(1200, np.float32)])    # a little padding is not a pause
    assert abs(measure_room(padded, SR).level_db - room.level_db) < 2


def test_units_are_cut_by_what_will_be_said() -> None:
    from bot.normalize import normalize

    said = lambda s: len(normalize(s))  # noqa: E731
    text = "Пружина: длина до — 25,0 см, после — 31,2 см, каждая ±0,05 см, а груз 1,25 кг, 2,50 кг и 3,75 кг."
    assert len(text) < 110 and said(text) > 200                      # short to read, long to say
    assert [u.text for u in split_units(text, limit=200)] == [text]   # by letters it would be one unit
    units = split_units(text, limit=200, measure=said)
    assert len(units) >= 2 and " ".join(u.text for u in units) == text
    assert all(said(u.text) <= 200 for u in units)
    assert units[0].pause_kind == "comma" and units[-1].pause_kind == ""


def test_sentence_is_cut_in_two_at_the_middle_mark() -> None:
    from bot.pauses import split_in_two

    assert split_in_two("Если складываешь или вычитаешь, абсолютные погрешности складываются: ноль целых пять сотых.") == (
        "Если складываешь или вычитаешь,", "абсолютные погрешности складываются: ноль целых пять сотых.")
    assert split_in_two("Раз два три — четыре пять шесть.") == ("Раз два три", "— четыре пять шесть.")
    assert split_in_two("Старинный замок стоит на горе.") is None                 # no mark inside
    assert split_in_two("Да, это так и есть на самом деле.") is None             # a part would be one word
    first, second = split_in_two("Он закр+ыл з+амок, а не зам+ок на дв+ери.")        # stress marks stay in place
    assert (first, second) == ("Он закр+ыл з+амок,", "а не зам+ок на дв+ери.")


def _phrase(seconds: float = 1.5, decay: float = 0.25, sr: int = 24000) -> np.ndarray:
    """A voiced sound that dies away over the last ``decay`` seconds, like a spoken phrase."""
    t = np.arange(int(seconds * sr)) / sr
    wav = 0.2 * np.sin(2 * np.pi * 180 * t)
    n = int(decay * sr)
    wav[-n:] *= np.linspace(1.0, 0.0, n) ** 3
    return wav.astype(np.float32)


def test_a_phrase_that_dies_away_does_not_end_abruptly() -> None:
    assert not ends_abruptly(_phrase(), 24000)


def test_a_phrase_stopped_in_the_middle_of_a_sound_ends_abruptly() -> None:
    cut = _phrase()[: -int(0.2 * 24000)]                 # stop it before most of the decay
    assert ends_abruptly(cut, 24000)
    assert end_level_db(cut, 24000) > -6


def test_silence_or_a_tiny_clip_is_not_an_abrupt_end() -> None:
    assert not ends_abruptly(np.zeros(24000, dtype=np.float32), 24000)
    assert not ends_abruptly(np.ones(100, dtype=np.float32), 24000)


def test_abrupt_end_is_faded_out_and_a_natural_one_is_left_alone() -> None:
    cut = _phrase()[: -int(0.2 * 24000)]
    soft = soften_end(cut, 24000)
    assert len(soft) == len(cut)
    assert abs(soft[-1]) < 1e-4 and np.max(np.abs(soft[-24:])) < 0.002      # ends at zero: no click
    assert np.array_equal(soft[: -int(0.04 * 24000)], cut[: -int(0.04 * 24000)])   # only the last 40 ms change
    natural = _phrase()
    assert soften_end(natural, 24000) is natural


def _with_added_sound(gap: float, sr: int = 24000) -> tuple[np.ndarray, float]:
    """A phrase, ``gap`` seconds of silence and a sound the model added, which runs to the
    end of the clip; also where the aligner hears the phrase's last sound."""
    phrase = _phrase(1.0)
    added = 0.1 * np.sin(2 * np.pi * 700 * np.arange(int(0.12 * sr)) / sr)
    wav = np.concatenate([phrase, np.zeros(int(gap * sr)), added]).astype(np.float32)
    return wav, 0.9                                  # the last sound is heard before it has died away


def test_sound_added_after_the_phrase_is_cut_off_in_the_pause() -> None:
    wav, last_end = _with_added_sound(0.25)
    assert ends_abruptly(wav, 24000)
    cut = drop_trailing_sound(wav, 24000, last_end)
    assert 0.95 <= len(cut) / 24000 <= 1.15           # the whole phrase and a little silence, no more
    assert np.array_equal(cut, wav[: len(cut)])
    assert not ends_abruptly(cut, 24000) and end_level_db(cut, 24000) < -40


def test_phrase_cut_in_the_middle_of_its_last_sound_is_left_as_it_is() -> None:
    cut_off = _phrase()[: -int(0.2 * 24000)]          # nothing dies away after the last word
    assert drop_trailing_sound(cut_off, 24000, 1.2) is cut_off


def test_phrase_that_ends_naturally_keeps_its_ending() -> None:
    natural = _phrase(1.0)
    kept = drop_trailing_sound(natural, 24000, 0.9)
    assert len(kept) / 24000 >= 0.93                  # only dead silence may go
    assert not ends_abruptly(kept, 24000)


def test_times_outside_the_clip_do_not_break_the_cut() -> None:
    wav, _ = _with_added_sound(0.25)
    assert drop_trailing_sound(wav, 24000, 9.0) is wav
    assert len(drop_trailing_sound(wav, 24000, -1.0)) > 0


def test_end_that_has_not_died_away_and_one_cut_in_mid_sound_are_told_apart() -> None:
    fading = _phrase()[: -int(0.125 * 24000)]         # stopped halfway through the decay
    assert ends_abruptly(fading, 24000) and not ends_abruptly(fading, 24000, louder_than=CUT_OFF_END_DB)
    assert ends_abruptly(_phrase()[: -int(0.2 * 24000)], 24000, louder_than=CUT_OFF_END_DB)



def _tone(seconds: float, sr: int = SR) -> np.ndarray:
    return (0.2 * np.sin(2 * np.pi * 180 * np.arange(int(seconds * sr)) / sr)).astype(np.float32)


def _silence(seconds: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(seconds * sr), dtype=np.float32)


def _longest_silence(wav: np.ndarray, start: float, end: float, sr: int = SR) -> float:
    """Seconds of the longest dead silence between two moments of the clip."""
    quiet = np.abs(wav[int(start * sr): int(end * sr)]) < 1e-3
    best = run = 0
    for q in quiet:
        run = run + 1 if q else 0
        best = max(best, run)
    return best / sr


def test_pause_goes_between_the_words_not_into_the_stop_inside_the_next_one() -> None:
    # "текст: рассказ, урок": no pause after the colon, and inside "рассказ" the usual short
    # silence before "к". The pause belongs after "текст", not inside "рассказ".
    wav = np.concatenate([_tone(0.5), _tone(0.2), _silence(0.05), _tone(0.25), _silence(0.3), _tone(0.4)])
    words = [TimedWord(0.0, 0.5, "текст:"), TimedWord(0.5, 1.0, "рассказ,"), TimedWord(1.3, 1.7, "урок")]
    out, stats = enforce_pauses(wav, SR, "текст: рассказ, урок", words, PauseSettings(comma=0.24), boundary_slack=0.02)
    added = (len(out) - len(wav)) / SR
    assert stats["extended"] == 1 and added == pytest.approx(0.24, abs=0.03)
    assert _longest_silence(out, 0.4, 0.8) >= 0.2                       # the pause is where "текст" ends
    assert _longest_silence(out, 0.8, 0.5 + added + 0.5) == pytest.approx(0.05, abs=0.01)   # "рассказ" is intact
    assert silence_inside_words(out, SR, [(0.0, 0.5), (0.5 + added, 1.0 + added)]) < 0.1


def test_pause_does_not_go_into_the_stop_inside_the_word_before_it() -> None:
    # "скорость, равную нулю": the short silence before "т" in the second half of "скорость"
    wav = np.concatenate([_tone(0.3), _silence(0.05), _tone(0.15), _tone(0.5), _silence(0.3), _tone(0.4)])
    words = [TimedWord(0.0, 0.5, "скорость,"), TimedWord(0.5, 1.0, "равную"), TimedWord(1.3, 1.7, "нулю")]
    out, stats = enforce_pauses(wav, SR, "скорость, равную нулю", words, PauseSettings(comma=0.24), boundary_slack=0.02)
    assert stats["extended"] == 1
    assert _longest_silence(out, 0.0, 0.45) == pytest.approx(0.05, abs=0.01)       # the word is left as it was
    assert _longest_silence(out, 0.45, 0.85) >= 0.2                     # the pause follows it


def test_pause_the_model_made_is_measured_in_full() -> None:
    # 0.3 s of silence after the comma, although the timings leave only 0.1 s between the words
    wav = np.concatenate([_tone(0.5), _silence(0.3), _tone(0.5), _tone(0.4)])
    words = [TimedWord(0.0, 0.6, "первое,"), TimedWord(0.7, 1.3, "второе"), TimedWord(1.3, 1.7, "третье")]
    out, stats = enforce_pauses(wav, SR, "первое, второе третье", words, PauseSettings(comma=0.24), boundary_slack=0.02)
    assert stats["extended"] == 0 and len(out) == len(wav)              # long enough already: nothing is added


def test_silence_inside_a_word_is_measured() -> None:
    wav = np.concatenate([_tone(0.3), _silence(0.18), _tone(0.3), _silence(0.4), _tone(0.3)])
    assert silence_inside_words(wav, SR, [(0.0, 0.78), (1.18, 1.48)]) == pytest.approx(0.18, abs=0.03)
    assert silence_inside_words(wav, SR, [(0.0, 0.3), (0.48, 0.78), (1.18, 1.48)]) == 0.0   # pauses between words do not count
    assert silence_inside_words(wav, SR, []) == 0.0
    assert silence_inside_words(np.zeros(100, dtype=np.float32), SR, [(0.0, 1.0)]) == 0.0


def test_pause_stays_before_a_word_that_begins_softly() -> None:
    # ", что": a quiet "ш", the stop before "т", then the vowel. The silence at the comma runs
    # on into the word, but the pause must not be made in the middle of it.
    soft = 0.01 * np.sin(2 * np.pi * 3000 * np.arange(int(0.06 * SR)) / SR).astype(np.float32)   # "ш": -26 dB
    wav = np.concatenate([_tone(0.5), _silence(0.03), soft, _silence(0.07), _tone(0.15), _tone(0.4)])
    words = [TimedWord(0.0, 0.5, "знаю,"), TimedWord(0.53, 0.81, "что"), TimedWord(0.81, 1.21, "дальше")]
    out, stats = enforce_pauses(wav, SR, "знаю, что дальше", words, PauseSettings(comma=0.24), boundary_slack=0.02)
    assert stats["extended"] == 1
    added = (len(out) - len(wav)) / SR
    assert 0.05 <= added <= 0.24                         # the silence that was there counts
    # everything added lies before the word: from its first sound on, the clip is as it was
    word_start = int(0.53 * SR)
    assert np.array_equal(out[word_start + len(out) - len(wav) + int(0.03 * SR):], wav[word_start + int(0.03 * SR):])


def _hiss(seconds: float, level: float = 0.1, sr: int = SR) -> np.ndarray:
    """A "ш"-like sound: noise with nothing below 2 kHz."""
    rng = np.random.default_rng(3)
    spectrum = np.fft.rfft(rng.standard_normal(int(seconds * sr)))
    spectrum[: int(2000 * seconds)] = 0
    noise = np.fft.irfft(spectrum, int(seconds * sr))
    return (level * noise / np.abs(noise).max()).astype(np.float32)


def test_running_speech_is_cut_where_one_sound_gives_way_to_the_next() -> None:
    # "то, что" said without a stop: the vowel of "то" runs straight into the "ш" of "что".
    # The alignment hears the vowel until 0.50 and the "ш" from 0.60; the joint is at 0.55.
    wav = np.concatenate([_tone(0.55), _hiss(0.15), _silence(0.05), _tone(0.2), _tone(0.3)])
    words = [TimedWord(0.3, 0.50, "то,"), TimedWord(0.60, 0.95, "что"), TimedWord(0.95, 1.25, "нужно")]
    planned, stats = plan_pauses(wav, SR, "то, что нужно", words, PauseSettings(comma=0.24), boundary_slack=0.02)
    assert stats["extended"] == 1 and len(planned) == 1 and planned[0].through_sound
    assert planned[0].position / SR == pytest.approx(0.55, abs=0.015)       # not the quietest spot: the joint
    assert planned[0].samples == int(0.24 * SR)


def test_pause_between_two_words_passes_the_check_and_one_inside_a_word_does_not() -> None:
    between = PauseInsert(position=int(0.50 * SR), samples=int(0.24 * SR))
    inside = PauseInsert(position=int(1.00 * SR), samples=int(0.24 * SR), through_sound=True)
    # the clip with both pauses in it, as a fresh alignment sees it: the second word begins
    # right after the first pause, the third one has the second pause in the middle of it
    spans = [(0.0, 0.50), (0.74, 1.10), (1.15, 1.80)]
    assert inserts_inside_words([between, inside], spans, SR) == [inside]
    assert inserts_inside_words([between], spans[:2], SR) == []
    assert inserts_inside_words([], spans, SR) == []


def test_pause_at_the_very_edge_of_a_word_is_not_counted_as_inside_it() -> None:
    pause = PauseInsert(position=int(0.50 * SR), samples=int(0.24 * SR))
    assert inserts_inside_words([pause], [(0.0, 0.51), (0.735, 1.2)], SR) == []      # within the alignment's accuracy
    assert inserts_inside_words([pause], [(0.0, 0.45), (0.47, 1.2)], SR) == [pause]  # 30 ms of the word before the pause
