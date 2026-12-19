"""
Locates the FFmpeg executable
"""
import logging
import os
import shutil

logger = logging.getLogger(__name__)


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
