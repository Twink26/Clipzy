"""
Scores moments of a video by how likely viewers are to replay them, using the
model made by train_replayed.py
"""
import logging
import re
from typing import Dict, List

import joblib
import numpy as np

import config
from src.segmenter import get_words
from src.sound import compute_sound_features

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 30  # the model learned from parts of this length
WINDOW_STEP = 10
MIN_WORDS = 15
# Phrases from an advertisement's offer, which usually comes at its end
AD_OFFER = (
    r"\bpromo code|\b(?:use|using|enter|with) (?:(?:my|our|the) )?code (?!words?\b)\w+|"
    r"% off|percent off|\bfree trial|\bfor free at\b|\bwww\b|money[- ]back guarantee|"
    r"\b(?:dot com|\.com),? ?(?:slash|/)|today's episode is (?:also )?brought|"
    r"\bterms and conditions"
)
OFFER = re.compile(AD_OFFER, re.IGNORECASE)
# "Sponsor" also comes up in conversation, so alone it only rules out its own clip
AD = re.compile(AD_OFFER + r"|\bsponsor", re.IGNORECASE)
CLOSING_SHARE = 0.05  # the end of a video is sign-offs, which the model never learned from
AD_LEAD_UP = 60  # seconds of advertisement before the first offer phrase
AD_TAIL = 10  # and after the last one


def find_ads(words: List[Dict]) -> List[tuple]:
    """Return (start, end) times of the advertisements in a transcript."""
    text = " ".join(w["text"] for w in words)
    word_positions = np.cumsum([0] + [len(w["text"]) + 1 for w in words[:-1]])
    ads = []
    for match in OFFER.finditer(text):
        first = np.searchsorted(word_positions, match.start(), side="right") - 1
        last = np.searchsorted(word_positions, match.end() - 1, side="right") - 1
        start, end = words[first]["start"] - AD_LEAD_UP, words[last]["end"] + AD_TAIL
        if ads and start <= ads[-1][1]:
            ads[-1] = (ads[-1][0], end)
        else:
            ads.append((max(0, start), end))
    return ads


def compute_features(processor, texts: List[str], durations: List[float]):
    """Return (embeddings, text features, text feature names) for some passages."""
    texts = [processor.clean_text(text) for text in texts]
    embeddings = processor.embedding_model.encode(texts, batch_size=64, show_progress_bar=False)
    rows = []
    for text, duration in zip(texts, durations):
        row = processor.extract_text_features(text)
        row["duration"] = duration
        row["words_per_second"] = row["word_count"] / duration
        rows.append(row)
    columns = list(rows[0])
    return embeddings, np.array([[row[c] for c in columns] for row in rows], float), columns


class ReplayModel:
    """Trained model that predicts how much a passage is replayed"""

    def __init__(self, path: str = None):
        saved = joblib.load(path or config.REPLAY_MODEL_PATH)
        self.model = saved["model"]
        self.columns = saved["columns"]
        self.sound_columns = saved.get("sound_columns")  # older models only use words

    def score(
        self, candidates: List[Dict], transcription: Dict, processor, sound: Dict = None
    ) -> List[Dict]:
        """
        Add a viral_score to each candidate clip, leaving out advertisements and
        the end of the video. sound comes from SoundRecogniser.listen, and is
        needed if the model has sound_columns.

        The video is scored in overlapping windows and a clip gets the average
        of the windows it covers, so its length doesn't affect its score.
        """
        words = get_words(transcription)
        word_starts = np.array([w["start"] for w in words])
        starts, texts = [], []
        for start in np.arange(0, transcription["duration"], WINDOW_STEP):
            a, b = np.searchsorted(word_starts, [start, start + WINDOW_SECONDS])
            if b - a >= MIN_WORDS:
                starts.append(start)
                texts.append(" ".join(w["text"] for w in words[a:b]))
        if not texts:
            return []

        embeddings, features, columns = compute_features(
            processor, texts, [WINDOW_SECONDS] * len(texts)
        )
        if columns != self.columns:
            raise ValueError("The replay model needs retraining: its features have changed")
        starts = np.array(starts)
        inputs = [embeddings, features]
        if self.sound_columns:
            sound_features, columns = compute_sound_features(sound, starts, starts + WINDOW_SECONDS)
            if columns != self.sound_columns:
                raise ValueError("The replay model needs retraining: its sounds have changed")
            inputs.append(sound_features)
        window_scores = self.model.predict(np.hstack(inputs))

        ads = find_ads(words)
        closing = transcription["duration"] * (1 - CLOSING_SHARE)
        scored = []
        for clip in candidates:
            if clip["end_time"] > closing:
                continue
            if AD.search(clip["text"]) or any(
                clip["start_time"] < end and clip["end_time"] > start for start, end in ads
            ):
                continue
            overlap = np.minimum(starts + WINDOW_SECONDS, clip["end_time"]) - np.maximum(
                starts, clip["start_time"]
            )
            overlap = overlap.clip(min=0)
            if overlap.sum() > 0:
                score = float(np.average(window_scores, weights=overlap))
                scored.append({**clip, "viral_score": score})
        return scored
