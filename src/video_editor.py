"""
Video editing module for Clipzy
Handles video trimming, resizing, and caption overlay for reel generation
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import VideoFileClip, TextClip, CompositeVideoClip, ImageClip
from moviepy.video.fx import resize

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


def render_caption(text: str, max_width: int) -> np.ndarray:
    """Draw wrapped, centered, outlined text on a transparent RGBA image."""
    font = load_caption_font(config.CAPTION_FONT_SIZE)
    stroke = max(2, config.CAPTION_FONT_SIZE // 12)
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
        fill=config.CAPTION_COLOR,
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


class VideoEditor:
    """Handles video editing operations for reel generation"""
    
    def __init__(self):
        """Initialize video editor"""
        pass
    
    def trim_video(self, video_path: str, start_time: float, end_time: float, 
                   output_path: str = None) -> str:
        """
        Trim video segment from start to end time
        
        Args:
            video_path: Path to input video
            start_time: Start time in seconds
            end_time: End time in seconds
            output_path: Path to save trimmed video. If None, creates temp file
            
        Returns:
            Path to trimmed video file
        """
        logger.info(f"Trimming video: {start_time}s to {end_time}s")
        
        if output_path is None:
            output_path = str(Path(video_path).parent / f"trimmed_{start_time}_{end_time}.mp4")
        
        try:
            video = VideoFileClip(video_path)
            trimmed = video.subclip(start_time, end_time)
            trimmed.write_videofile(
                output_path,
                codec='libx264',
                audio_codec='aac',
                temp_audiofile='temp-audio.m4a',
                remove_temp=True,
                verbose=False,
                logger=None
            )
            trimmed.close()
            video.close()
            
            logger.info(f"Trimmed video saved to: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error trimming video: {str(e)}")
            raise
    
    def resize_to_reel(self, video_path: str, output_path: str = None) -> str:
        """
        Resize video to reel format (9:16 aspect ratio), as set by config.REEL_FIT
        
        Args:
            video_path: Path to input video
            output_path: Path to save resized video. If None, overwrites input
            
        Returns:
            Path to resized video file
        """
        logger.info("Resizing video to 9:16 aspect ratio...")
        
        if output_path is None:
            output_path = video_path
        
        target_width, target_height = config.TARGET_RESOLUTION
        
        try:
            video = VideoFileClip(video_path)
            size = (target_width, target_height)
            frame_fit = fill_frame if config.REEL_FIT == "crop" else fit_frame_on_blur
            resized = video.fl_image(lambda frame: frame_fit(frame, size))
            
            resized.write_videofile(
                output_path,
                codec='libx264',
                audio_codec='aac',
                temp_audiofile='temp-audio.m4a',
                remove_temp=True,
                verbose=False,
                logger=None
            )
            
            resized.close()
            video.close()
            
            logger.info(f"Resized video saved to: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error resizing video: {str(e)}")
            raise
    
    def create_caption_clip(self, text: str, duration: float, 
                           start_time: float = 0, position: str = None) -> ImageClip:
        """
        Create a text caption clip
        
        Args:
            text: Caption text
            duration: Duration of caption in seconds
            start_time: Start time in video
            position: Position ('top', 'center', 'bottom'). If None, uses config
            
        Returns:
            ImageClip with the rendered caption
        """
        position = position or config.CAPTION_POSITION
        
        # Drawn with Pillow because MoviePy's TextClip needs ImageMagick
        image = render_caption(text, max_width=config.TARGET_RESOLUTION[0] - 100)

        # Determine vertical position
        target_height = config.TARGET_RESOLUTION[1]
        if position == 'top':
            y_pos = 100
        elif position == 'center':
            y_pos = (target_height - image.shape[0]) // 2
        else:  # bottom
            y_pos = target_height - 150 - image.shape[0]

        return (
            ImageClip(image)
            .set_duration(duration)
            .set_start(start_time)
            .set_position(('center', y_pos))
        )
    
    def add_captions(self, video_path: str, captions: List[Dict], 
                    output_path: str = None) -> str:
        """
        Add captions to video
        
        Args:
            video_path: Path to input video
            captions: List of caption dicts with 'text', 'start', 'end' keys
            output_path: Path to save video with captions. If None, overwrites input
            
        Returns:
            Path to video with captions
        """
        logger.info(f"Adding {len(captions)} captions to video...")
        
        if output_path is None:
            output_path = video_path
        
        try:
            video = VideoFileClip(video_path)
            
            # Create caption clips
            caption_clips = []
            for caption in captions:
                text = caption.get('text', '')
                start = caption.get('start', 0)
                end = caption.get('end', start + 2)
                duration = end - start
                position = caption.get('position', None)
                
                if text:
                    txt_clip = self.create_caption_clip(text, duration, start, position)
                    caption_clips.append(txt_clip)
            
            # Composite video with captions
            final_video = CompositeVideoClip([video] + caption_clips)
            
            final_video.write_videofile(
                output_path,
                codec='libx264',
                audio_codec='aac',
                temp_audiofile='temp-audio.m4a',
                remove_temp=True,
                verbose=False,
                logger=None
            )
            
            final_video.close()
            video.close()
            for clip in caption_clips:
                clip.close()
            
            logger.info(f"Video with captions saved to: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error adding captions: {str(e)}")
            raise

    def apply_branding_overlay(self, video_path: str, output_path: str = None) -> str:
        """
        Apply branding (text or image watermark) to video.
        """
        if not config.BRANDING_ENABLED:
            logger.info("Branding disabled; skipping overlay.")
            return video_path

        if output_path is None:
            output_path = video_path

        try:
            video = VideoFileClip(video_path)
            clips = [video]

            # Determine position
            pos = config.BRANDING_POSITION.lower()
            alignment_map = {
                "top-left": ("left", "top"),
                "top-right": ("right", "top"),
                "bottom-left": ("left", "bottom"),
                "bottom-right": ("right", "bottom"),
            }
            position = alignment_map.get(pos, ("right", "top"))

            # Branding image
            branding_image = config.BRANDING_IMAGE_PATH
            if branding_image:
                image_path = Path(branding_image)
                if image_path.exists():
                    logo_clip = (
                        ImageClip(str(image_path))
                        .set_duration(video.duration)
                        .resize(width=min(200, int(video.w * 0.2)))
                        .set_position(position)
                        .set_opacity(config.BRANDING_OPACITY)
                    )
                    clips.append(logo_clip)
                else:
                    logger.warning(f"Branding image not found: {branding_image}")

            # Branding text
            branding_text = config.BRANDING_TEXT.strip()
            if branding_text:
                text_clip = (
                    TextClip(
                        branding_text,
                        fontsize=config.BRANDING_TEXT_SIZE,
                        color=config.BRANDING_TEXT_COLOR,
                        font="Arial-Bold",
                        method="caption",
                    )
                    .set_duration(video.duration)
                    .set_position(position)
                    .set_opacity(config.BRANDING_OPACITY)
                )
                clips.append(text_clip)

            final_video = CompositeVideoClip(clips)
            final_video.write_videofile(
                output_path,
                codec="libx264",
                audio_codec="aac",
                temp_audiofile="temp-audio.m4a",
                remove_temp=True,
                verbose=False,
                logger=None,
            )

            final_video.close()
            video.close()
            for clip in clips[1:]:
                clip.close()

            logger.info(f"Branding overlay applied: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Error applying branding overlay: {str(e)}")
            raise
    
    def create_reel(self, video_path: str, start_time: float, end_time: float,
                   captions: List[Dict] = None, output_path: str = None) -> str:
        """
        Create a complete reel: trim, resize, and add captions
        
        Args:
            video_path: Path to input video
            start_time: Start time in seconds
            end_time: End time in seconds
            captions: List of caption dicts (optional)
            output_path: Path to save final reel. If None, generates filename
            
        Returns:
            Path to final reel file
        """
        logger.info(f"Creating reel from {start_time}s to {end_time}s")
        
        if output_path is None:
            video_name = Path(video_path).stem
            output_path = str(config.OUTPUT_DIR / f"reel_{video_name}_{start_time}_{end_time}.mp4")
        
        # Ensure output directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Step 1: Trim video
            temp_trimmed = str(Path(output_path).parent / f"temp_trimmed_{start_time}.mp4")
            self.trim_video(video_path, start_time, end_time, temp_trimmed)
            
            # Step 2: Resize to reel format
            temp_resized = str(Path(output_path).parent / f"temp_resized_{start_time}.mp4")
            self.resize_to_reel(temp_trimmed, temp_resized)

            working_path = temp_resized

            # Step 3: Apply branding if enabled
            temp_branded = None
            if config.BRANDING_ENABLED:
                temp_branded = str(Path(output_path).parent / f"temp_branded_{start_time}.mp4")
                working_path = self.apply_branding_overlay(temp_resized, temp_branded)
                Path(temp_resized).unlink(missing_ok=True)
            
            # Step 4: Add captions if provided
            if captions:
                # Adjust caption timestamps relative to start_time
                adjusted_captions = []
                for caption in captions:
                    adj_caption = caption.copy()
                    adj_caption['start'] = caption.get('start', 0) - start_time
                    adj_caption['end'] = caption.get('end', end_time) - start_time
                    # Ensure timestamps are within clip duration
                    adj_caption['start'] = max(0, adj_caption['start'])
                    adj_caption['end'] = min(end_time - start_time, adj_caption['end'])
                    adjusted_captions.append(adj_caption)
                
                self.add_captions(working_path, adjusted_captions, output_path)
                
                # Clean up temp files
                Path(temp_trimmed).unlink(missing_ok=True)
                if working_path != output_path:
                    Path(working_path).unlink(missing_ok=True)
                if temp_branded:
                    Path(temp_branded).unlink(missing_ok=True)
            else:
                # No captions, just rename resized file
                Path(working_path).replace(output_path)
                Path(temp_trimmed).unlink(missing_ok=True)
                if temp_branded:
                    Path(temp_branded).unlink(missing_ok=True)
            
            logger.info(f"Reel created successfully: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error creating reel: {str(e)}")
            # Clean up temp files on error
            Path(temp_trimmed).unlink(missing_ok=True)
            Path(temp_resized).unlink(missing_ok=True)
            if 'temp_branded' in locals() and temp_branded:
                Path(temp_branded).unlink(missing_ok=True)
            raise

