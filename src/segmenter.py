"""
Turns a word-timestamped transcript into candidate clips and captions
"""
from typing import Dict, List

SENTENCE_ENDINGS = (".", "?", "!", "…", "।")
PAUSE_SECONDS = 0.8  # a silence this long counts as a sentence break
START_SPACING = 5.0  # minimum gap between candidate start times
SAME_STORY_SECONDS = 20.0  # picks closer than this are probably one story
END_PADDING = 0.3  # keeps the last word from being clipped

CAPTION_MAX_WORDS = 5
CAPTION_MAX_SECONDS = 2.5
CAPTION_MAX_HOLD = 0.5  # how long a caption may linger into a pause


def get_words(transcription: Dict) -> List[Dict]:
    """Flatten a transcript to words, estimating times where Whisper gave none."""
    words = []
    for segment in transcription["segments"]:
        if segment.get("words"):
            for word in segment["words"]:
                text = word["word"]
                # Whisper splits "well-known" into " well" + "-known"
                if words and text[:1] and not text[0].isspace() and not text[0].isalnum():
                    words[-1]["text"] += text.strip()
                    words[-1]["end"] = float(word["end"])
                elif text.strip():
                    words.append({
                        "text": text.strip(),
                        "start": float(word["start"]),
                        "end": float(word["end"]),
                    })
        else:
            tokens = segment["text"].split()
            step = (segment["end"] - segment["start"]) / max(len(tokens), 1)
            for i, token in enumerate(tokens):
                start = segment["start"] + i * step
                words.append({"text": token, "start": start, "end": start + step})
    return words


def _ends_sentence(words: List[Dict], i: int) -> bool:
    return (
        i == len(words) - 1
        or words[i]["text"].rstrip("\"'”’)").endswith(SENTENCE_ENDINGS)
        or words[i + 1]["start"] - words[i]["end"] >= PAUSE_SECONDS
    )


def build_candidates(
    transcription: Dict, min_duration: float, max_duration: float, every_edge: bool = False
) -> List[Dict]:
    """
    Build clips of min_duration to max_duration seconds that start and end on
    sentence boundaries. Each start gets a short, a medium and a long version.
    If no sentence ends inside the allowed range, the clip ends on a word.
    With every_edge, all sentence starts and ends are combined instead, and a
    sentence's opening "And" is left out.
    """
    words = get_words(transcription)
    video_end = transcription["duration"]
    targets = [min_duration, (min_duration + max_duration) / 2, max_duration]

    candidates = []
    last_start = None
    for first in range(len(words)):
        start = words[first]["start"]
        if first > 0 and not _ends_sentence(words, first - 1):
            # Without sentence breaks for a while, start mid-sentence anyway
            if start - last_start < max_duration:
                continue
        if not every_edge and last_start is not None and start - last_start < START_SPACING:
            continue
        if start + min_duration > video_end:
            break
        last_start = start
        if (
            every_edge
            and words[first]["text"].lower().rstrip(",") == "and"
            and not _ends_sentence(words, first)
            and words[first + 1]["start"] + min_duration <= video_end
        ):
            first += 1
            start = words[first]["start"]

        in_range = []
        for i in range(first, len(words)):
            if words[i]["end"] > start + max_duration:
                break
            in_range.append(i)
        if not in_range:
            continue

        long_enough = [i for i in in_range if words[i]["end"] >= start + min_duration]
        ends = [i for i in long_enough if _ends_sentence(words, i)] or long_enough
        # Nothing long enough: the next word is far off, so pad with the pause
        ends = ends or in_range[-1:]

        chosen = set(ends) if every_edge else {
            min(ends, key=lambda i: abs(words[i]["end"] - start - t)) for t in targets
        }
        for last in sorted(chosen):
            end = words[last]["end"] + END_PADDING
            if last + 1 < len(words):
                end = min(end, max(words[last + 1]["start"], words[last]["end"]))
            end = min(max(end, start + min_duration), start + max_duration, video_end)
            candidates.append({
                "start_time": round(start, 2),
                "end_time": round(end, 2),
                "duration": round(end - start, 2),
                "text": " ".join(w["text"] for w in words[first:last + 1]),
                "words": (first, last),
            })
    return candidates


def select_top_segments(segments: List[Dict], limit: int) -> List[Dict]:
    """
    Pick the best segments that don't overlap. Segments close together are
    usually one story, so those are only used if there is nothing else.
    """
    ranked = sorted(segments, key=lambda s: s.get("rank_score", s["viral_score"]), reverse=True)
    selected = []
    for gap in (SAME_STORY_SECONDS, 0):
        for segment in ranked:
            if len(selected) == limit:
                return selected
            if all(
                segment["end_time"] + gap <= other["start_time"]
                or segment["start_time"] >= other["end_time"] + gap
                for other in selected
            ):
                selected.append(segment)
    return selected


def build_captions(transcription: Dict, start_time: float, end_time: float) -> List[Dict]:
    """
    Split the speech between two times into short captions. Times are relative
    to the full video; VideoEditor.create_reel shifts them to the clip.
    """
    words = [
        w for w in get_words(transcription)
        if start_time <= (w["start"] + w["end"]) / 2 < end_time
    ]

    groups = []
    for i, word in enumerate(words):
        if (
            not groups
            or _ends_sentence(words, i - 1)
            or len(groups[-1]) == CAPTION_MAX_WORDS
            or word["end"] - groups[-1][0]["start"] > CAPTION_MAX_SECONDS
        ):
            groups.append([])
        groups[-1].append(word)

    captions = []
    for i, group in enumerate(groups):
        start = max(group[0]["start"], start_time)
        # Hold briefly so captions don't flicker between words
        end = group[-1]["end"] + CAPTION_MAX_HOLD
        if i + 1 < len(groups):
            end = min(end, groups[i + 1][0]["start"])
        end = min(end, end_time)
        if end > start:
            captions.append({
                "text": " ".join(w["text"] for w in group),
                "start": start,
                "end": end,
            })
    if captions:
        first = captions[0]["text"]
        captions[0]["text"] = first[:1].upper() + first[1:]
    return captions
