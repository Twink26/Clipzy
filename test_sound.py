"""
Tests for the sound features. No model or video is needed.
Run with: python -m pytest test_sound.py
"""
import numpy as np

from src.sound import compute_sound_features

LAUGHTER = 13


def sound(steps=12):
    return {"sounds": np.zeros((steps, 521), np.float16), "loudness": np.full(steps, -20.0)}


def feature(data, name, start, end):
    rows, names = compute_sound_features(data, [start], [end])
    return rows[0, names.index(name)]


def test_laughter_shows_up_where_it_was_heard():
    data = sound()
    data["sounds"][6:8, LAUGHTER] = 0.6  # 30-40 s
    assert feature(data, "laughter_peak", 30, 60) > 0.4
    assert feature(data, "laughter_peak", 0, 30) < 0
    assert feature(data, "applause_peak", 30, 60) == 0


def test_loudness_is_compared_with_the_rest_of_the_video():
    quiet, loud = sound(), sound()
    loud["loudness"] += 15
    assert feature(quiet, "loudness_average", 0, 30) == feature(loud, "loudness_average", 0, 30)


def test_passage_running_past_the_end():
    assert np.isfinite(feature(sound(3), "loudness_average", 20, 50))
