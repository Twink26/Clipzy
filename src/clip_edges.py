"""
Ranks clips by how well they start and end as well as by their replay score, so
a clip covers a whole thought instead of stopping partway through it
"""
import re
from typing import Dict, List

import numpy as np

from src.segmenter import SENTENCE_ENDINGS, _ends_sentence

# How much each point matters, in standard deviations of the replay score
TOPIC_CHANGE = 0.8  # the topic changes at the clip's edge
TOPIC_CHANGE_INSIDE = 0.8  # ...or, against it, just inside the edge
LENGTH = 0.4  # room for a whole story; full marks halfway to the maximum
ENDS_ON_QUESTION = 2.0
QUESTION_NEAR_END = 1.0  # usually the interviewer moving on
ENDS_MID_SENTENCE = 1.0
STARTS_MID_THOUGHT = 1.5
STARTS_MID_SENTENCE = 1.5
STARTS_AFTER_AND = 0.5  # it still continues an earlier thought, but often stands alone
STARTS_ON_ANSWER = 1.0  # the question came just before the clip
POINTS_BACK = 1.0  # the first sentence says "its" or "they" about something unheard

NEAR_EDGE_SECONDS = 10
CONTEXT = 3  # sentences compared on each side of a possible topic change
MID_THOUGHT = re.compile(
    r"(and|but|so|because|or|then|which|also|plus|yeah|yes|yep|no|right|okay|ok|"
    r"exactly|totally|sure|mm-hmm|he|she|it|they|that|that's|it's|he's|she's|they're|"
    r"um+|uh+|oh|ah|mm+|mhm|hm+|wow|well|absolutely|definitely|interesting|again|"
    r"i mean|i guess|i don't (?:know|think so)|(?:do )?you know what i)\b",
    re.IGNORECASE,
)
# Not "it" or "this", which often refer to something in the same sentence
REFERS_BACK = re.compile(
    r"\b(he|him|his|she|her|hers|they|them|their|theirs|its|those|these|"
    r"(?:for|of|about|by|after|like) that(?=\W*$| is\b| was\b))\b",
    re.IGNORECASE,
)


def opening_penalty(sentences: List[str], first: int) -> float:
    """Rate how hard it is to follow a clip that starts with the given sentence."""
    text = re.sub(r"^and,? ", "", sentences[first], flags=re.IGNORECASE)  # clips leave it out
    one_word_reply = len(text.split()) == 1
    penalty = STARTS_MID_THOUGHT * bool(MID_THOUGHT.match(text) or one_word_reply)
    penalty += STARTS_AFTER_AND * (text != sentences[first])
    penalty += POINTS_BACK * bool(REFERS_BACK.search(text))
    if first > 0:
        before = sentences[first - 1].rstrip("\"'”’)")
        penalty += STARTS_ON_ANSWER * before.endswith("?")
        # Sentences are also split at pauses, which can fall in the middle of one
        penalty += STARTS_MID_SENTENCE * (not before.endswith(SENTENCE_ENDINGS))
    return penalty


def split_sentences(words: List[Dict]) -> List[tuple]:
    """Return (first word, last word) positions of each sentence."""
    sentences, first = [], 0
    for i in range(len(words)):
        if _ends_sentence(words, i):
            sentences.append((first, i))
            first = i + 1
    return sentences


def topic_changes(embeddings: np.ndarray) -> np.ndarray:
    """
    Rate the break before each sentence, and the one after the last, from 0
    (same topic) to 1 (biggest change in this video).
    """
    count = len(embeddings)
    change = np.ones(count + 1)
    for i in range(1, count):
        before = embeddings[max(0, i - CONTEXT):i].mean(axis=0)
        after = embeddings[i:i + CONTEXT].mean(axis=0)
        norm = np.linalg.norm(before) * np.linalg.norm(after)
        change[i] = 1 - before @ after / max(norm, 1e-9)
    inner = change[1:count]
    if len(inner):
        change[1:count] = inner.argsort().argsort() / len(inner)
    return change


def rank_by_edges(
    clips: List[Dict], words: List[Dict], processor, min_duration: float, max_duration: float
) -> List[Dict]:
    """Add a rank_score to clips that already have a viral_score."""
    if not clips:
        return []
    sentences = split_sentences(words)
    texts = [" ".join(w["text"] for w in words[a:b + 1]) for a, b in sentences]
    change = topic_changes(
        processor.embedding_model.encode(texts, batch_size=64, show_progress_bar=False)
    )
    asks = np.array(["?" in text for text in texts])
    opening = [opening_penalty(texts, i) for i in range(len(texts))]
    sentence_of = np.repeat(np.arange(len(sentences)), [b - a + 1 for a, b in sentences])
    break_times = np.array([words[a]["start"] for a, _ in sentences] + [words[-1]["end"]])

    scores = np.array([c["viral_score"] for c in clips])
    spread = scores.std() or 1.0
    full_length = max((max_duration - min_duration) / 2, 1)

    ranked = []
    for clip, replay in zip(clips, (scores - scores.mean()) / spread):
        first_word, last_word = clip["words"]
        first, last = sentence_of[first_word], sentence_of[last_word]
        start_change, end_change = change[first], change[last + 1]

        # A bigger change just inside an edge means the clip should have been cut there
        inside = np.arange(first + 1, last + 1)
        near_start = inside[break_times[inside] < clip["start_time"] + NEAR_EDGE_SECONDS]
        near_end = inside[break_times[inside] > clip["end_time"] - NEAR_EDGE_SECONDS]
        missed = max([0, *(change[near_start] - start_change)]) + max(
            [0, *(change[near_end] - end_change)]
        )

        last_text = words[last_word]["text"].rstrip("\"'”’)")
        rank = (
            replay
            + TOPIC_CHANGE * (start_change + end_change)
            - TOPIC_CHANGE_INSIDE * missed
            + LENGTH * min(1, (clip["duration"] - min_duration) / full_length)
            - ENDS_ON_QUESTION * last_text.endswith("?")
            - QUESTION_NEAR_END * bool(asks[near_end].any())
            - ENDS_MID_SENTENCE * (not last_text.endswith(SENTENCE_ENDINGS))
            - opening[first]
        )
        ranked.append({**clip, "rank_score": float(rank)})
    return ranked
