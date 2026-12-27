"""
Ranks clips by how well they start and end as well as by their replay score, so
a clip covers a whole thought instead of stopping partway through it
"""
import re
from typing import Dict, List

import numpy as np

from src.segmenter import PAUSE_SECONDS, SENTENCE_ENDINGS, _ends_sentence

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
ENDS_ON_SETUP = 2.0  # the last sentence announces something that the clip leaves out
NEXT_SENTENCE_CONTINUES = 1.0  # the next sentence completes or explains the last one
TRAILS_OFF = 1.5
ENDS_ON_REACTION = 0.7  # people laugh or clap at the end, so it probably has a punchline
MISSES_REACTION = 0.7  # they do so just after it

REACTION_LEVEL = 0.2  # how sure the sound recogniser must be
REACTION_HOLD = 3.0  # seconds a clip may continue after its last word for a reaction
PAUSE_HOLD = 0.7  # and for a pause, so that it doesn't end abruptly
MISSED_WITHIN = 8.0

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

LEAD_IN = r"^(?:(?:all right|alright|okay|ok|so|and|now|well|yeah|right|then)\W+)*"
SETUP = re.compile(
    LEAD_IN + r"(?:here we go|let's (?!not\b|say\b)|let me |follow me|are you ready|ready\W*$|"
    r"check (?:this|it|out)|watch this|guess what|listen to this|"
    r"i(?:'ll| will|'m going to|'m gonna| want to|'d like to) (?:show|tell|explain|give)|"
    r"you (?:can|could|have to) think (?:about|of) (?:it|this))|"
    r"\b(?:this way|like this|the following|as follows|here's (?:why|how|what|the thing)|"
    r"(?:\w+'s|is|are|was|were) this)\W*$|"
    r"\b(?:two|three|four|five|several|a few|a couple of) "
    r"(?:\w+ )?(?:things|reasons|ways|types|kinds|steps|rules|questions)\b(?! that\b)",
    re.IGNORECASE,
)
# Short answers like "Yeah" are left out: conversations are full of them
CONTINUES = re.compile(
    r"(?:and|but|so|because|or|then|which|also|plus|like|until|unless|except|"
    r"meaning|for example|for instance|in other words|instead|that's (?:why|because|when|how)|"
    r"it's|it is|it was|this is because|he|she|they|those|these)\b",
    re.IGNORECASE,
)


def ending_penalty(sentences: List[str], last: int, pause: float) -> float:
    """Rate how unfinished a clip feels that ends with the given sentence and pause."""
    text = sentences[last].strip().rstrip("\"'”’)")
    penalty = ENDS_ON_SETUP * bool(SETUP.search(text))
    penalty += TRAILS_OFF * text.endswith(("...", "…", "-", ","))
    if last + 1 < len(sentences) and pause < PAUSE_SECONDS:
        penalty += NEXT_SENTENCE_CONTINUES * bool(CONTINUES.match(sentences[last + 1]))
    return penalty


def _reacts(reactions, start: float, end: float) -> bool:
    if reactions is None:
        return False
    return bool((reactions[max(0, int(start)):max(0, int(np.ceil(end)))] > REACTION_LEVEL).any())


def hold_ending(clip: Dict, words: List[Dict], reactions, max_duration: float) -> Dict:
    """Let a clip run on through laughter, applause or a pause until someone speaks."""
    last = clip["words"][1]
    spoken_until = words[last]["end"]
    limit = min(
        clip["start_time"] + max_duration,
        words[last + 1]["start"] - 0.05 if last + 1 < len(words) else clip["end_time"],
    )
    end = spoken_until + PAUSE_HOLD
    second = int(spoken_until)
    while second < spoken_until + REACTION_HOLD and _reacts(reactions, second, second + 1):
        second += 1
        end = max(end, min(second + 0.5, spoken_until + REACTION_HOLD))
    end = round(max(clip["end_time"], min(end, limit)), 2)
    return {**clip, "end_time": end, "duration": round(end - clip["start_time"], 2)}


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
    clips: List[Dict], words: List[Dict], processor, min_duration: float, max_duration: float,
    reactions=None
) -> List[Dict]:
    """
    Add a rank_score to clips that already have a viral_score. reactions comes
    from SoundRecogniser.listen, if it was used.
    """
    if not clips:
        return []
    sentences = split_sentences(words)
    texts = [" ".join(w["text"] for w in words[a:b + 1]) for a, b in sentences]
    change = topic_changes(
        processor.embedding_model.encode(texts, batch_size=64, show_progress_bar=False)
    )
    asks = np.array(["?" in text for text in texts])
    opening = [opening_penalty(texts, i) for i in range(len(texts))]
    closing = [
        ending_penalty(
            texts, i, words[b + 1]["start"] - words[b]["end"] if b + 1 < len(words) else 0
        )
        for i, (_, b) in enumerate(sentences)
    ]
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

        spoken_until = words[last_word]["end"]
        laughs_at_end = _reacts(reactions, spoken_until - 2, spoken_until + 2)
        laughs_after = _reacts(reactions, spoken_until + 2, spoken_until + MISSED_WITHIN)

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
            - closing[last]
            + ENDS_ON_REACTION * laughs_at_end
            - MISSES_REACTION * (laughs_after and not laughs_at_end)
        )
        ranked.append({**clip, "rank_score": float(rank)})
    return ranked
