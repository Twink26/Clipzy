"""
Describes the sound of a video (laughter, applause, music, shouting, loudness)
using YAMNet, Google's small sound recogniser
"""
import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download

from src.ffmpeg import SAMPLE_RATE

STEP_SECONDS = 5  # the sound is summarised in steps of this length
BLOCK_STEPS = 12  # how many are analysed at a time
# A fixed version, so that the file can't change under us
YAMNET = {
    "repo_id": "zeropointnine/yamnet-onnx",
    "filename": "yamnet.onnx",
    "revision": "ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf",
}


REACTIONS = [*range(13, 19), 58, 61, 62]  # laughter, clapping, cheering and applause


class SoundRecogniser:
    """Recognises 521 kinds of sound"""

    def __init__(self):
        self.session = onnxruntime.InferenceSession(
            hf_hub_download(**YAMNET), providers=["CPUExecutionProvider"]
        )

    def listen(self, audio: np.ndarray) -> dict:
        """
        Summarise every STEP_SECONDS of the audio: how strongly each kind of
        sound was heard, YAMNet's general description of it, and its loudness
        in decibels. "reactions" is the laughter or applause in every second.
        """
        step = STEP_SECONDS * SAMPLE_RATE
        audio = audio[:max(1, len(audio) // step) * step]
        sounds, descriptions, loudness, reactions = [], [], [], []
        for start in range(0, len(audio), step * BLOCK_STEPS):
            block = audio[start:start + step * BLOCK_STEPS]
            pieces = max(1, len(block) // step)
            if len(block) < SAMPLE_RATE:
                block = np.pad(block, (0, SAMPLE_RATE - len(block)))
            scores, embeddings, _ = self.session.run(None, {"waveform": block})
            sounds += [part.mean(axis=0) for part in np.array_split(scores, pieces)]
            descriptions += [part.mean(axis=0) for part in np.array_split(embeddings, pieces)]
            reactions += [
                part[:, REACTIONS].max()
                for part in np.array_split(scores, max(1, len(block) // SAMPLE_RATE))
                if len(part)
            ]
            loudness += [
                10 * np.log10(np.mean(part ** 2) + 1e-8) for part in np.array_split(block, pieces)
            ]
        return {
            "sounds": np.array(sounds, np.float16),
            "descriptions": np.array(descriptions, np.float16),
            "loudness": np.array(loudness, np.float32),
            "reactions": np.array(reactions, np.float32),
        }


# YAMNet's sounds that may matter to viewers, grouped
SOUND_GROUPS = {
    "speech": [0],
    "laughter": range(13, 19),
    "shouting": range(6, 12),
    "applause": [58, 61, 62, 64],
    "singing": range(24, 33),
    "music": range(132, 277),
    "silence": [494],
}


def compute_sound_features(sound: dict, starts, ends) -> tuple:
    """
    Return (features, names) for some passages of a video: the average and
    peak of each group of sounds and of the loudness, each compared with what
    is normal for that video.
    """
    heard = sound["sounds"].astype(np.float32)
    signals = np.column_stack(
        [heard[:, list(kinds)].max(axis=1) for kinds in SOUND_GROUPS.values()]
        + [sound["loudness"]]
    )
    names = [*SOUND_GROUPS, "loudness"]
    signals = np.clip(signals, -60, None)
    signals = signals - signals.mean(axis=0)

    rows = []
    for start, end in zip(starts, ends):
        first = min(round(start / STEP_SECONDS), len(signals) - 1)
        last = max(first + 1, round(end / STEP_SECONDS))
        passage = signals[first:last]
        rows.append(np.concatenate([passage.mean(axis=0), passage.max(axis=0)]))
    return np.array(rows), [f"{n}_average" for n in names] + [f"{n}_peak" for n in names]
