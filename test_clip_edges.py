"""
Tests for choosing where clips start and end. Run with: python test_clip_edges.py
"""
import numpy as np

from src.clip_edges import opening_penalty, rank_by_edges, split_sentences, topic_changes
from src.segmenter import build_candidates, get_words, select_top_segments


class FakeProcessor:
    """Sentences about cats and sentences about cars are different topics."""

    class embedding_model:
        @staticmethod
        def encode(texts, **kwargs):
            return np.array([[1.0, 0.1] if "cat" in t else [0.1, 1.0] for t in texts])


def transcript(sentences, seconds_each=5.0):
    words, time = [], 0.0
    for sentence in sentences:
        tokens = sentence.split()
        step = seconds_each / len(tokens)
        for token in tokens:
            words.append({"word": " " + token, "start": time, "end": time + step})
            time += step
    return {"duration": time, "segments": [{"words": words}]}


def best(sentences, low=15, high=40):
    data = transcript(sentences)
    clips = build_candidates(data, low, high, every_edge=True)
    clips = [{**c, "viral_score": 0.5} for c in clips]
    ranked = rank_by_edges(clips, get_words(data), FakeProcessor, low, high)
    return select_top_segments(ranked, 1)[0]["text"]


CAR = "The car drove down the road."
CAT = "My cat sat on the mat."


def test_clip_covers_the_whole_topic():
    text = best([CAR] * 6 + [CAT] * 6 + [CAR] * 6)
    # Any one of the three topics is a good answer, but not parts of two
    assert text in (" ".join([CAR] * 6), " ".join([CAT] * 6)), text


def test_does_not_end_on_a_question_or_start_mid_thought():
    text = best(["But the cat ran off."] + [CAT] * 5 + ["What did the cat do?"])
    assert text.startswith("My cat") and not text.endswith("?")


def test_openings_that_need_earlier_context_are_marked_down():
    fine = opening_penalty(["That was fun.", "There's this mountain of garbage in your mind."], 1)
    assert fine == 0
    assert opening_penalty(["You mentioned anxiety before."], 0) == 0
    for before, opening in [
        ("Why am I anxious?", "The reason is simple."),
        ("Life is short.", "How should people deal with its briefness?"),
        ("He was acting", "like a jackass."),
        ("That was fun.", "Um, the car broke down."),
        ("That was fun.", "I don't know why."),
        ("That was fun.", "Great."),
    ]:
        assert opening_penalty([before, opening], 1) > 0, opening


def test_opening_and_is_left_out():
    data = transcript([CAR, "And, there's this cat.", CAT, CAT, CAT])
    starts = {c["text"].split()[0] for c in build_candidates(data, 10, 20, every_edge=True)}
    assert "there's" in starts and "And," not in starts
    alone, dependent = "And there's this cat.", "And the reason for that is simple."
    assert opening_penalty([CAR, alone], 1) < opening_penalty([CAR, dependent], 1)
    assert opening_penalty([CAR, alone], 1) < opening_penalty([CAR, "And so it left."], 1)


def test_topic_change_is_found():
    change = topic_changes(FakeProcessor.embedding_model.encode([CAR] * 4 + [CAT] * 4))
    assert change[1:8].argmax() + 1 == 4


def test_sentences_cover_every_word():
    words = get_words(transcript([CAR, CAT, CAR]))
    assert split_sentences(words) == [(0, 5), (6, 11), (12, 17)]


def test_neighbouring_clips_are_only_used_when_needed():
    def clip(start, end, score):
        return {"start_time": start, "end_time": end, "viral_score": score}
    clips = [clip(0, 20, 0.9), clip(21, 40, 0.8), clip(100, 120, 0.5)]
    assert [c["start_time"] for c in select_top_segments(clips, 2)] == [0, 100]
    assert len(select_top_segments(clips, 3)) == 3


def test_nothing_to_rank():
    assert rank_by_edges([], [], FakeProcessor, 15, 60) == []


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
