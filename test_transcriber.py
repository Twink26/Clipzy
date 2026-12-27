"""
Tests for leaving out what Whisper made up. No model or video is needed.
Run with: python -m pytest test_transcriber.py
"""
from types import SimpleNamespace

from src.transcriber import drop_guesses


def segment(text, confidence=-0.3, compression=1.7, probability=0.9):
    words = [SimpleNamespace(word=f" {w}", probability=probability) for w in text.split()]
    return SimpleNamespace(
        text=text, avg_logprob=confidence, compression_ratio=compression, words=words
    )


def kept(*segments):
    return [s.text for s in drop_guesses(list(segments))]


def test_clear_speech_is_kept():
    assert kept(segment("I went to London."), segment("Yeah.")) == ["I went to London.", "Yeah."]


def test_unsure_passages_are_left_out():
    assert kept(segment("Comparatively topically.", confidence=-2.1)) == []
    assert kept(segment("Namenge.", probability=0.01)) == []


def test_a_stuck_phrase_is_left_out_but_its_neighbours_stay():
    loop = [segment("I'm sorry.", compression=12.8) for _ in range(10)]
    thanks = segment("Thank you, Bradley.", compression=12.8)
    assert kept(*loop, thanks) == ["Thank you, Bradley."]
    assert kept(segment("I don't know what I'm doing, " * 12, compression=15.3)) == []


def test_people_may_repeat_themselves():
    sorry = [segment("I'm so sorry.", compression=2.3) for _ in range(5)]
    assert len(kept(*sorry)) == 5
    assert kept(segment("We got it, we got it, we got it.")) == ["We got it, we got it, we got it."]
