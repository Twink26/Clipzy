"""
Tests for scoring clips with the replay model, using a fake model.
Run with: python test_replay_model.py
"""
import numpy as np

from src.replay_model import AD, ReplayModel, find_ads


class FakeProcessor:
    """Marks passages that contain the word 'exciting'."""

    class embedding_model:
        @staticmethod
        def encode(texts, **kwargs):
            return np.array([[float("exciting" in t)] for t in texts])

    clean_text = staticmethod(lambda text: text)
    extract_text_features = staticmethod(lambda text: {"word_count": len(text.split())})


class FakeModel:
    predict = staticmethod(lambda X: X[:, 0])


def score(clips):
    words = [
        {"word": " exciting" if 60 <= i / 2 < 90 else " word", "start": i / 2, "end": i / 2 + 0.5}
        for i in range(400)
    ]
    model = ReplayModel.__new__(ReplayModel)
    model.model, model.columns = FakeModel, ["word_count", "duration", "words_per_second"]
    model.sound_columns = None
    transcript = {"duration": 200, "segments": [{"words": words}]}
    return model.score(clips, transcript, FakeProcessor)


def clip(start, end, text="hello"):
    return {"start_time": start, "end_time": end, "text": text}


def test_exciting_part_scores_highest():
    calm, exciting, longer = score([clip(120, 150), clip(60, 90), clip(45, 105)])
    assert exciting["viral_score"] > longer["viral_score"] > calm["viral_score"]


def test_length_alone_does_not_change_the_score():
    short, long = score([clip(130, 145), clip(130, 190)])
    assert abs(short["viral_score"] - long["viral_score"]) < 1e-9


def test_ads_are_left_out():
    assert score([clip(60, 90, "Use code PODCAST for 20% off")]) == []
    assert AD.search("Try it for free at our site")
    for talk in ("the moral code of honor was off", "a ZIP code ending in six", "use code words"):
        assert not AD.search(talk)


def test_end_of_the_video_is_left_out():
    assert score([clip(170, 198)]) == [] and len(score([clip(150, 185)])) == 1


def spoken(text, start):
    return [
        {"text": word, "start": start + i / 2, "end": start + i / 2 + 0.5}
        for i, word in enumerate(text.split())
    ]


def test_whole_ad_is_found_from_its_offer():
    words = (
        spoken("we were talking about life", 0)
        + spoken("this supplement helps my recovery", 200)
        + spoken("it has a 30-day money-back guarantee", 240)
        + spoken("so use the code PODCAST at checkout", 260)
        + spoken("welcome back to the show", 400)
    )
    [(start, end)] = find_ads(words)
    assert 100 < start <= 200 and 262 < end < 400


def test_talking_about_sponsors_is_not_an_ad_break():
    assert find_ads(spoken("he got the league to sponsor the team", 100)) == []
    assert find_ads([]) == []


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
