"""
Tests for clip boundaries and captions. Run with: python test_segmenter.py
"""
from src.segmenter import build_candidates, build_captions, get_words, select_top_segments


def make_transcript(seconds=120, sentence_words=14, punctuation="."):
    """Two words a second, with a sentence end every `sentence_words` words."""
    words = []
    for i in range(seconds * 2):
        end_mark = punctuation if (i + 1) % sentence_words == 0 else ""
        words.append({"word": f" w{i}{end_mark}", "start": i / 2, "end": i / 2 + 0.5})
    return {"duration": seconds, "segments": [{"words": words}]}


def test_durations_respect_limits():
    for low, high in [(15, 60), (20, 45), (30, 60), (5, 10), (12, 13)]:
        clips = build_candidates(make_transcript(), low, high)
        assert clips, (low, high)
        assert all(low <= c["duration"] <= high for c in clips), (low, high)
        assert all(c["end_time"] <= 120 for c in clips)


def test_clips_vary_in_length_and_end_on_sentences():
    clips = build_candidates(make_transcript(), 15, 60)
    assert len({c["duration"] for c in clips}) > 1
    # The end of the speech also counts as a boundary
    assert all(c["text"].endswith((".", "w239")) for c in clips)


def test_unpunctuated_speech_still_gives_clips():
    clips = build_candidates(make_transcript(punctuation=""), 15, 30)
    assert len(clips) > 1
    assert all(15 <= c["duration"] <= 30 for c in clips)


def test_video_too_short_or_silent():
    assert build_candidates(make_transcript(seconds=10), 15, 60) == []
    assert build_candidates({"duration": 60, "segments": []}, 15, 60) == []


def test_selection_skips_overlaps():
    def clip(start, end, score):
        return {"start_time": start, "end_time": end, "viral_score": score}
    picked = select_top_segments([clip(0, 20, .7), clip(10, 30, .9), clip(30, 50, .5)], 5)
    assert [c["start_time"] for c in picked] == [10, 30]


def test_first_caption_starts_with_a_capital():
    words = [{"word": w, "start": i, "end": i + 1} for i, w in enumerate([" And", " there's", " more"])]
    captions = build_captions({"duration": 3, "segments": [{"words": words}]}, 1, 3)
    assert captions[0]["text"].startswith("There's")


def test_captions_cover_every_word_without_overlapping():
    captions = build_captions(make_transcript(), 7, 28)
    assert " ".join(c["text"] for c in captions).split()[0] == "W14"
    assert sum(len(c["text"].split()) for c in captions) == 42
    assert captions[0]["start"] >= 7 and captions[-1]["end"] <= 28
    assert all(a["end"] <= b["start"] for a, b in zip(captions, captions[1:]))


def test_hyphenated_word_pieces_are_joined():
    words = [{"word": " well", "start": 0, "end": .3}, {"word": "-known", "start": .3, "end": .6}]
    assert [w["text"] for w in get_words({"segments": [{"words": words}]})] == ["well-known"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
