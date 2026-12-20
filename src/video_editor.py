"""
Video editing module for Clipzy
Handles video trimming, resizing, and caption overlay for reel generation
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import VideoFileClip

import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Tried in order when CAPTION_FONT is unset or missing
BOLD_FONTS = [
    "arialbd.ttf",  # Windows
    "Arial Bold.ttf",  # macOS
    "DejaVuSans-Bold.ttf",  # Linux
    "LiberationSans-Bold.ttf",
]


def load_caption_font(size: int) -> ImageFont.ImageFont:
    for name in [config.CAPTION_FONT, *BOLD_FONTS]:
        if not name:
            continue
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            if name == config.CAPTION_FONT:
                logger.warning(f"CAPTION_FONT could not be loaded: {name}")
    return ImageFont.load_default(size)


def render_text(text: str, max_width: int, font_size: int, color: str) -> np.ndarray:
    """Draw wrapped, centered, outlined text on a transparent RGBA image."""
    font = load_caption_font(font_size)
    stroke = max(2, font_size // 12)
    measure = ImageDraw.Draw(Image.new("RGBA", (1, 1)))

    lines = []
    for word in text.split():
        joined = f"{lines[-1]} {word}" if lines else word
        if lines and measure.textlength(joined, font=font) + 2 * stroke <= max_width:
            lines[-1] = joined
        else:
            lines.append(word)
    wrapped = "\n".join(lines)

    style = dict(font=font, stroke_width=stroke, align="center", spacing=stroke * 2)
    left, top, right, bottom = measure.multiline_textbbox((0, 0), wrapped, **style)
    image = Image.new("RGBA", (int(right - left) + 2, int(bottom - top) + 2), (0, 0, 0, 0))
    ImageDraw.Draw(image).multiline_text(
        (1 - left, 1 - top),
        wrapped,
        fill=color,
        stroke_fill=config.CAPTION_BACKGROUND,
        **style,
    )
    return np.array(image)


def _scale(frame: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    shrinking = size[0] < frame.shape[1]
    return cv2.resize(
        frame, size, interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    )


def fill_frame(frame: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Center-crop a frame so it fills the (width, height) given."""
    width, height = size
    h, w = frame.shape[:2]
    crop_w = min(w, round(h * width / height))
    crop_h = min(h, round(w * height / width))
    x, y = (w - crop_w) // 2, (h - crop_h) // 2
    return _scale(frame[y:y + crop_h, x:x + crop_w], size)


def fit_frame_on_blur(frame: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Show the whole frame, with a blurred, darkened copy filling the rest."""
    width, height = size
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    fit_w, fit_h = min(width, round(w * scale)), min(height, round(h * scale))
    if (fit_w, fit_h) == (width, height):
        return _scale(frame, size)

    # Blurring a small copy looks the same and is far faster
    small = fill_frame(frame, (width // 8, height // 8))
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=6)
    canvas = cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)
    canvas = cv2.convertScaleAbs(canvas, alpha=0.6)

    x, y = (width - fit_w) // 2, (height - fit_h) // 2
    canvas[y:y + fit_h, x:x + fit_w] = _scale(frame, (fit_w, fit_h))
    return canvas


class Overlay:
    """An RGBA image shown on the reel at (x, y) between two times."""

    def __init__(self, image: np.ndarray, x: int, y: int, start: float = 0,
                 end: float = float("inf"), opacity: float = 1.0):
        # Cut off anything outside the reel
        width, height = config.TARGET_RESOLUTION
        left, top = max(0, -x), max(0, -y)
        image = image[top:height - y, left:width - x].astype(np.float32)
        self.x, self.y = x + left, y + top
        self.start, self.end = start, end
        alpha = image[:, :, 3:] / 255 * opacity
        self.color = image[:, :, :3] * alpha + 0.5  # + 0.5 rounds to nearest
        self.keep = 1 - alpha

    def draw(self, frame: np.ndarray) -> None:
        # Blending only this area is much faster than MoviePy's CompositeVideoClip
        h, w = self.color.shape[:2]
        area = frame[self.y:self.y + h, self.x:self.x + w]
        area[:] = (area * self.keep + self.color).astype(np.uint8)


class VideoEditor:
    """Handles video editing operations for reel generation"""
    
    def __init__(self):
        """Initialize video editor"""
        pass
    
    def create_caption(self, text: str, start: float, end: float,
                       position: str = None) -> Overlay:
        """
        Create a caption
        
        Args:
            text: Caption text
            start: Time in the reel when it appears
            end: Time in the reel when it disappears
            position: Position ('top', 'center', 'bottom'). If None, uses config
        """
        position = position or config.CAPTION_POSITION
        width, height = config.TARGET_RESOLUTION
        image = render_text(
            text,
            max_width=width - 100,
            font_size=config.CAPTION_FONT_SIZE,
            color=config.CAPTION_COLOR,
        )

        if position == 'top':
            y = 100
        elif position == 'center':
            y = (height - image.shape[0]) // 2
        else:  # bottom
            y = height - 150 - image.shape[0]
        return Overlay(image, (width - image.shape[1]) // 2, y, start, end)

    def create_branding(self) -> List[Overlay]:
        """Create the logo and text watermark set in the config, if any."""
        if not config.BRANDING_ENABLED:
            return []

        width, height = config.TARGET_RESOLUTION
        images = []
        if config.BRANDING_IMAGE_PATH:
            if Path(config.BRANDING_IMAGE_PATH).exists():
                logo = Image.open(config.BRANDING_IMAGE_PATH).convert("RGBA")
                logo_width = min(200, int(width * 0.2))
                logo_height = max(1, round(logo.height * logo_width / logo.width))
                images.append(np.array(logo.resize((logo_width, logo_height))))
            else:
                logger.warning(f"Branding image not found: {config.BRANDING_IMAGE_PATH}")

        if config.BRANDING_TEXT.strip():
            images.append(render_text(
                config.BRANDING_TEXT,
                max_width=width // 2,
                font_size=config.BRANDING_TEXT_SIZE,
                color=config.BRANDING_TEXT_COLOR,
            ))

        position = config.BRANDING_POSITION.lower()
        return [
            Overlay(
                image,
                x=0 if position.endswith("left") else width - image.shape[1],
                y=height - image.shape[0] if position.startswith("bottom") else 0,
                opacity=config.BRANDING_OPACITY,
            )
            for image in images
        ]

    def create_reel(self, video_path: str, start_time: float, end_time: float,
                   captions: List[Dict] = None, output_path: str = None) -> str:
        """
        Create a complete reel. Trimming, fitting to 9:16, branding and captions
        are all applied in one encode, which is faster and loses less quality
        than saving the video after each step.
        
        Args:
            video_path: Path to input video
            start_time: Start time in seconds
            end_time: End time in seconds
            captions: List of caption dicts with 'text', 'start' and 'end' (optional).
                Times are relative to the input video.
            output_path: Path to save final reel. If None, generates filename
            
        Returns:
            Path to final reel file
        """
        logger.info(f"Creating reel from {start_time}s to {end_time}s")
        
        if output_path is None:
            video_name = Path(video_path).stem
            output_path = str(config.OUTPUT_DIR / f"reel_{video_name}_{start_time}_{end_time}.mp4")
        
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Encode under a temporary name so a failed run never leaves a broken reel
        temp_name = f"temp_{uuid.uuid4().hex}"
        temp_video = output.parent / f"{temp_name}.mp4"
        temp_audio = output.parent / f"{temp_name}.m4a"
        
        video = None
        try:
            video = VideoFileClip(video_path)
            trimmed = video.subclip(start_time, min(end_time, video.duration))
            
            frame_fit = fill_frame if config.REEL_FIT == "crop" else fit_frame_on_blur
            overlays = self.create_branding()
            for caption in captions or []:
                start = max(0, caption.get('start', 0) - start_time)
                end = min(trimmed.duration, caption.get('end', end_time) - start_time)
                if caption.get('text') and end > start:
                    overlays.append(self.create_caption(
                        caption['text'], start, end, caption.get('position')
                    ))
            
            def make_frame(get_frame, t):
                frame = frame_fit(get_frame(t), config.TARGET_RESOLUTION)
                for overlay in overlays:
                    if overlay.start <= t < overlay.end:
                        overlay.draw(frame)
                return frame

            reel = trimmed.fl(make_frame)
            reel.write_videofile(
                str(temp_video),
                fps=video.fps,
                codec='libx264',
                audio_codec='aac',
                temp_audiofile=str(temp_audio),
                remove_temp=True,
                verbose=False,
                logger=None
            )
            temp_video.replace(output)
            
            logger.info(f"Reel created successfully: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error creating reel: {str(e)}")
            raise
        finally:
            if video is not None:
                video.close()
            temp_video.unlink(missing_ok=True)
            temp_audio.unlink(missing_ok=True)
