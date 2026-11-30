from __future__ import annotations

from bot.engine import effective_cpus
from bot.qwen_worker import expected_frames, frame_cap, frames_ok
from bot.reference import Word, pick_reference_window, window_text


def speech(start: float, n: int, *, step: float = 0.4, prob: float = 0.95, sentence_every: int = 8) -> list[Word]:
    """n fluent words starting at ``start``; a short pause and a full stop every few words."""
    words, t = [], start
    for k in range(n):
        end_of_sentence = (k + 1) % sentence_every == 0
        words.append(Word(t, t + step - 0.05, f" слово{k}" + ("." if end_of_sentence else ""), prob))
        t += step + (0.35 if end_of_sentence else 0.0)
    return words


def duration(words: list[Word], picked: tuple[int, int]) -> float:
    return words[picked[1]].end - words[picked[0]].start


def test_no_words_means_no_speech() -> None:
    assert pick_reference_window([]) is None
    assert pick_reference_window([Word(0, 1, "  ")]) is None


def test_short_recording_is_used_whole() -> None:
    words = speech(0.5, 20)          # ~9 s
    assert pick_reference_window(words) == (0, len(words) - 1)


def test_long_recording_gives_window_of_comfortable_length() -> None:
    words = speech(0.0, 120)         # ~50 s
    picked = pick_reference_window(words)
    assert picked is not None
    assert 6.0 <= duration(words, picked) <= 15.0
    assert words[picked[1]].text.endswith(".")        # ends at a sentence boundary
    assert picked[0] == 0 or words[picked[0] - 1].text.endswith(".")  # and starts at one


def test_skips_uncertain_intro_and_prefers_clear_speech() -> None:
    intro = speech(0.0, 30, prob=0.35)                # mumbling over music: low confidence
    clear = speech(intro[-1].end + 2.0, 60, prob=0.97)
    words = intro + clear
    i, j = pick_reference_window(words)
    assert i >= len(intro), "window should start in the clear part"


def test_avoids_window_with_long_gap_inside() -> None:
    first = speech(0.0, 16)                           # ~7 s
    second = speech(first[-1].end + 6.0, 40)          # 6 s of music/silence, then ~17 s of speech
    words = first + second
    i, j = pick_reference_window(words)
    gaps = [b.start - a.end for a, b in zip(words[i:j + 1], words[i + 1:j + 1])]
    assert max(gaps) < 1.5


def test_sparse_words_are_penalised() -> None:
    sparse = [Word(t * 3.0, t * 3.0 + 0.4, " да", 0.99) for t in range(8)]   # a word every 3 s
    dense = speech(sparse[-1].end + 1.0, 60, prob=0.9)
    i, _ = pick_reference_window(sparse + dense)
    assert i >= len(sparse)


def test_unbroken_speech_without_pauses_still_gives_a_window() -> None:
    words = [Word(k * 0.3, k * 0.3 + 0.3, f" слово{k}", 0.9) for k in range(200)]   # 60 s, no pauses
    picked = pick_reference_window(words)
    assert picked is not None and 6.0 <= duration(words, picked) <= 15.0


def test_window_text_joins_words_cleanly() -> None:
    words = [Word(0, 1, " Привет,"), Word(1, 2, " мир"), Word(2, 3, "!")]
    assert window_text(words, 0, 2) == "Привет, мир!"


def test_frame_sanity_limits() -> None:
    text = "а" * 150                                   # ~10 s of speech -> ~125 frames
    assert 100 < expected_frames(text) < 150
    assert frames_ok(text, 125)
    assert not frames_ok(text, frame_cap(text))       # ran to the limit: the model is rambling
    assert not frames_ok(text, 20)                    # far too short: text was skipped
    assert frames_ok("Да.", 12)                       # short texts are not judged on minimum length


def test_effective_cpus_is_positive() -> None:
    assert effective_cpus() >= 1


def test_time_estimate_learns_from_measurements(tmp_path) -> None:
    from bot.engine import VoiceEngine

    engine = VoiceEngine(voices_dir=tmp_path / "v", models_dir=tmp_path / "m")
    short, long = "Привет, как дела?", "Это предложение. " * 60
    assert engine.estimate_seconds(short) < 10
    before = engine.estimate_seconds(long)
    engine._sec_per_char[True] = 0.03          # as if batched generation turned out twice as fast
    assert engine.estimate_seconds(long) < before
    assert engine.estimate_seconds(short) < 10  # single-chunk estimate is tracked separately
