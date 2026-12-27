"""
Locates the FFmpeg executable and reads audio with it
"""
import logging
import os
import shutil
import subprocess

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000  # what both Whisper and the sound recogniser expect


def find_ffmpeg() -> str:
    """Locate FFmpeg: FFMPEG_PATH, then PATH, then the copy bundled with MoviePy."""
    configured = os.getenv("FFMPEG_PATH")
    if configured:
        if os.path.isfile(configured):
            return configured
        logger.warning(f"FFMPEG_PATH does not exist, ignoring it: {configured}")

    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_audio(path: str) -> np.ndarray:
    """Decode a media file to 16 kHz mono float32 samples."""
    result = subprocess.run(
        [
            find_ffmpeg(), "-nostdin", "-i", str(path),
            "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le",
            "-ar", str(SAMPLE_RATE), "-",
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        error = result.stderr.decode("utf-8", "replace")[-500:]
        raise RuntimeError(f"FFmpeg could not read audio from {path}: {error}")
    return np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768.0
