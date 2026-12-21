"""
Scores moments of a podcast by how likely viewers are to replay them, using the
model made by train_replayed.py
"""
import logging
import re
from typing import Dict, List

import joblib
import numpy as np

import config
from src.segmenter import get_words

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 30  # the model learned from parts of this length
WINDOW_STEP = 10
MIN_WORDS = 15
AD = re.compile(
    r"\bsponsor|\bpromo code|\bcode [A-Z]{4,}|% off|percent off|free trial|"
    r"\b(?:dot com|\.com) ?(?:slash|/)|today's episode is brought|terms and conditions",
    re.IGNORECASE,
)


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

    def score(self, candidates: List[Dict], transcription: Dict, processor) -> List[Dict]:
        """
        Add a viral_score to each candidate clip, leaving out advertisements.

        The podcast is scored in overlapping windows and a clip gets the average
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
        window_scores = self.model.predict(np.hstack([embeddings, features]))

        starts = np.array(starts)
        scored = []
        for clip in candidates:
            if AD.search(clip["text"]):
                continue
            overlap = np.minimum(starts + WINDOW_SECONDS, clip["end_time"]) - np.maximum(
                starts, clip["start_time"]
            )
            overlap = overlap.clip(min=0)
            if overlap.sum() > 0:
                score = float(np.average(window_scores, weights=overlap))
                scored.append({**clip, "viral_score": score})
        return scored
