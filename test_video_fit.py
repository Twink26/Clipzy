"""
Tests for fitting frames to the reel shape. Run with: python test_video_fit.py
"""
import numpy as np

from src.video_editor import fill_frame, fit_frame_on_blur

SIZE = (1080, 1920)


def edge_marked_frame(width, height):
    """Grey frame with a red left edge and a blue right edge."""
    frame = np.full((height, width, 3), 128, np.uint8)
    frame[:, :width // 20] = (255, 0, 0)
    frame[:, -(width // 20):] = (0, 0, 255)
    return frame


def test_output_is_always_reel_sized():
    for w, h in [(1920, 1080), (1620, 1080), (1080, 1080), (720, 1280), (1080, 1920), (1080, 2400), (853, 480)]:
        for fit in (fit_frame_on_blur, fill_frame):
            result = fit(edge_marked_frame(w, h), SIZE)
            assert result.shape == (1920, 1080, 3) and result.dtype == np.uint8, (w, h)


def test_blur_keeps_the_sides_and_crop_does_not():
    frame = edge_marked_frame(1920, 1080)
    row = fit_frame_on_blur(frame, SIZE)[960]
    assert row[5].tolist() == [255, 0, 0] and row[-5].tolist() == [0, 0, 255]
    row = fill_frame(frame, SIZE)[960]
    assert row[5].tolist() == [128] * 3 and row[-5].tolist() == [128] * 3


def test_vertical_video_is_untouched():
    frame = edge_marked_frame(1080, 1920)
    assert np.array_equal(fit_frame_on_blur(frame, SIZE), frame)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
