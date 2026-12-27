"""
Speech-to-text transcription module using Whisper
"""
import json
import re
from collections import Counter

from faster_whisper import WhisperModel
from typing import List, Dict, Optional
import logging
from pathlib import Path

from src.ffmpeg import SAMPLE_RATE, load_audio

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# When Whisper gets stuck it retries with more randomness. Above this, it makes up
# words for laughter and people talking over each other.
TEMPERATURES = [0.0, 0.2, 0.4]
MIN_CONFIDENCE = -1.0  # average log probability of about 30 seconds of speech
MIN_WORD_PROBABILITY = 0.3  # average over one sentence
MAX_COMPRESSION = 2.4  # text that compresses better than this repeats itself
MAX_REPEATS = 3


def _repeats_itself(text: str) -> bool:
    """Whether a passage says one phrase of up to eight words over and over."""
    words = re.findall(r"[\w']+", text.lower())
    return any(
        len(words) > MAX_REPEATS * size
        and sum(a == b for a, b in zip(words, words[size:])) >= 0.9 * (len(words) - size)
        for size in range(1, 9)
    )


def drop_guesses(segments: List) -> List:
    """
    Leave out what Whisper wasn't sure it heard, and phrases it got stuck on.
    No caption is better than a wrong one.
    """
    def key(segment):
        # Segments from the same 30 seconds or so share these values
        return segment.avg_logprob, segment.compression_ratio, segment.text.strip().lower()

    counts = Counter(key(s) for s in segments)
    kept = []
    for segment in segments:
        words = segment.words or []
        stuck = segment.compression_ratio > MAX_COMPRESSION and (
            counts[key(segment)] > MAX_REPEATS or _repeats_itself(segment.text)
        )
        unsure = segment.avg_logprob < MIN_CONFIDENCE or (
            words and sum(w.probability for w in words) / len(words) < MIN_WORD_PROBABILITY
        )
        if not stuck and not unsure:
            kept.append(segment)
    return kept


class Transcriber:
    """Transcribes audio/video to text with timestamps"""
    
    def __init__(self, model_name: str = "small"):
        """
        Initialize Whisper model
        
        Args:
            model_name: Whisper model size (tiny, base, small, medium, large)
        """
        logger.info(f"Loading Whisper model: {model_name}")
        # int8 makes it practical without a graphics card
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        logger.info("Model loaded successfully")
    
    def transcribe(self, audio_path: str, language: str = "en") -> Dict:
        """
        Transcribe audio file to text
        
        Args:
            audio_path: Path to audio/video file
            language: Language code (e.g., 'en', 'es', 'fr')
            
        Returns:
            Dictionary with transcription and segments
        """
        try:
            logger.info(f"Transcribing: {audio_path}")
            audio = load_audio(audio_path)
            found, info = self.model.transcribe(
                audio,
                language=language,
                word_timestamps=True,
                # Otherwise one unpunctuated passage makes Whisper drop punctuation
                # for the rest of a long video, and clips need sentence ends
                condition_on_previous_text=False,
                temperature=TEMPERATURES
            )
            
            found = list(found)  # the transcribing happens here
            segments = []
            for segment in drop_guesses(found):
                segments.append({
                    'id': segment.id,
                    'start': float(segment.start),
                    'end': float(segment.end),
                    'text': segment.text.strip(),
                    'words': [
                        {'word': w.word, 'start': float(w.start), 'end': float(w.end)}
                        for w in segment.words or []
                    ]
                })
            
            transcription = {
                'text': ' '.join(s['text'] for s in segments),
                'language': info.language,
                'segments': segments,
                'duration': len(audio) / SAMPLE_RATE
            }
            
            logger.info(f"Transcription complete. Found {len(segments)} segments, "
                        f"left out {len(found) - len(segments)} unclear ones")
            return transcription
            
        except Exception as e:
            logger.error(f"Error transcribing audio: {str(e)}")
            raise
    
    def get_segments_in_range(self, transcription: Dict, start_time: float, end_time: float) -> List[Dict]:
        """
        Get transcription segments within a time range
        
        Args:
            transcription: Full transcription dictionary
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            List of segments within the time range
        """
        segments = []
        for segment in transcription['segments']:
            if segment['start'] >= start_time and segment['end'] <= end_time:
                segments.append(segment)
        return segments
    
    def get_text_in_range(self, transcription: Dict, start_time: float, end_time: float) -> str:
        """
        Get combined text for segments within a time range
        
        Args:
            transcription: Full transcription dictionary
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            Combined text string
        """
        segments = self.get_segments_in_range(transcription, start_time, end_time)
        return ' '.join([seg['text'] for seg in segments])
    
    def save_transcript(self, transcription: Dict, output_path: str, format: str = "json") -> str:
        """
        Save transcription to file
        
        Args:
            transcription: Transcription dictionary
            output_path: Path to save transcript. If directory, generates filename
            format: Format to save ('json', 'txt', 'srt', 'vtt')
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        
        # If directory, generate filename
        if output_path.is_dir() or not output_path.suffix:
            video_name = "transcript"
            ext_map = {
                'json': '.json',
                'txt': '.txt',
                'srt': '.srt',
                'vtt': '.vtt'
            }
            output_path = output_path / f"{video_name}{ext_map.get(format, '.json')}"
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "json":
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(transcription, f, indent=2, ensure_ascii=False)
        
        elif format == "txt":
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(f"Language: {transcription.get('language', 'unknown')}\n")
                f.write(f"Duration: {transcription.get('duration', 0):.2f} seconds\n")
                f.write(f"Segments: {len(transcription.get('segments', []))}\n")
                f.write("\n" + "="*60 + "\n\n")
                for segment in transcription.get('segments', []):
                    start = segment['start']
                    end = segment['end']
                    text = segment['text']
                    f.write(f"[{start:.2f}s - {end:.2f}s]\n{text}\n\n")
        
        elif format == "srt":
            with open(output_path, 'w', encoding='utf-8') as f:
                for idx, segment in enumerate(transcription.get('segments', []), 1):
                    start = self._format_timestamp(segment['start'])
                    end = self._format_timestamp(segment['end'])
                    text = segment['text']
                    f.write(f"{idx}\n{start} --> {end}\n{text}\n\n")
        
        elif format == "vtt":
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write("WEBVTT\n\n")
                for segment in transcription.get('segments', []):
                    start = self._format_timestamp_vtt(segment['start'])
                    end = self._format_timestamp_vtt(segment['end'])
                    text = segment['text']
                    f.write(f"{start} --> {end}\n{text}\n\n")
        
        else:
            raise ValueError(f"Unsupported format: {format}. Use 'json', 'txt', 'srt', or 'vtt'")
        
        logger.info(f"Transcript saved to: {output_path} (format: {format})")
        return str(output_path)
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format timestamp for SRT format (HH:MM:SS,mmm)"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    def _format_timestamp_vtt(self, seconds: float) -> str:
        """Format timestamp for VTT format (HH:MM:SS.mmm)"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
