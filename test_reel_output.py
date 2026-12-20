"""
Tests for rendering a reel in one pass. Run with: python test_reel_output.py
"""
import tempfile
from pathlib import Path

import numpy as np
from moviepy.editor import AudioClip, ColorClip, VideoFileClip
from PIL import Image

import config
from src.video_editor import Overlay, VideoEditor


def make_video(path, seconds=4, audio=True):
    clip = ColorClip((640, 360), color=(0, 0, 200), duration=seconds)
    if audio:
        tone = AudioClip(lambda t: 0.3 * np.sin(2 * np.pi * 440 * t), duration=seconds, fps=44100)
        clip = clip.set_audio(tone)
    clip.write_videofile(
        str(path), fps=24, audio_codec="aac", temp_audiofile=str(path) + ".m4a",
        verbose=False, logger=None,
    )


def bright_pixels(frame, rows):
    return int((frame[rows].min(axis=2) > 200).sum())


def test_reel_has_captions_branding_and_audio():
    saved = config.BRANDING_ENABLED, config.BRANDING_TEXT
    config.BRANDING_ENABLED, config.BRANDING_TEXT = True, "Clipzy"
    try:
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "in.mp4", Path(folder) / "out.mp4"
            make_video(source)
            captions = [{"text": "Hello there", "start": 1.0, "end": 2.0}]
            VideoEditor().create_reel(str(source), 1, 3, captions, str(target))

            reel = VideoFileClip(str(target))
            assert reel.size == [1080, 1920] and abs(reel.duration - 2) < 0.1
            assert reel.audio is not None
            bottom, top = slice(1600, 1900), slice(0, 100)
            assert bright_pixels(reel.get_frame(0.5), bottom) > 500  # caption showing
            assert bright_pixels(reel.get_frame(1.5), bottom) == 0  # caption over
            assert bright_pixels(reel.get_frame(1.5), top) > 200  # watermark
            reel.close()
            assert sorted(p.name for p in Path(folder).iterdir()) == ["in.mp4", "out.mp4"]
    finally:
        config.BRANDING_ENABLED, config.BRANDING_TEXT = saved


def test_silent_video_with_logo():
    saved = config.BRANDING_ENABLED, config.BRANDING_IMAGE_PATH
    try:
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "in.mp4", Path(folder) / "out.mp4"
            logo = Path(folder) / "logo.png"
            Image.new("RGB", (400, 200), "white").save(logo)
            config.BRANDING_ENABLED, config.BRANDING_IMAGE_PATH = True, str(logo)
            make_video(source, audio=False)
            VideoEditor().create_reel(str(source), 0, 2, None, str(target))

            reel = VideoFileClip(str(target))
            assert reel.audio is None
            assert bright_pixels(reel.get_frame(1), slice(0, 100)) > 15000  # 200x100 logo
            reel.close()
    finally:
        config.BRANDING_ENABLED, config.BRANDING_IMAGE_PATH = saved


def test_overlay_larger_than_the_reel_is_cut_off():
    frame = np.zeros((1920, 1080, 3), np.uint8)
    Overlay(np.full((2000, 1200, 4), 255, np.uint8), x=-60, y=-40).draw(frame)
    assert frame.min() == 255


def test_failure_leaves_no_files():
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "in.mp4", Path(folder) / "out.mp4"
        make_video(source)
        try:
            VideoEditor().create_reel(str(source), 100, 110, None, str(target))
        except Exception:
            pass
        else:
            raise AssertionError("expected a start time past the end to fail")
        assert [p.name for p in Path(folder).iterdir()] == ["in.mp4"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
