"""
Speech-to-text transcription module using Whisper
"""
import json
import subprocess

import numpy as np
from faster_whisper import WhisperModel
from typing import List, Dict, Optional
import logging
from pathlib import Path

from src.ffmpeg import find_ffmpeg

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000  # what Whisper expects


class Transcriber:
    """Transcribes audio/video to text with timestamps"""
    
    def __init__(self, model_name: str = "small"):
        """
        Initialize Whisper model
        
        Args:
            model_name: Whisper model size (tiny, base, small, medium, large)
        """
        self.ffmpeg_path = find_ffmpeg()
        logger.info(f"Using FFmpeg: {self.ffmpeg_path}")

        logger.info(f"Loading Whisper model: {model_name}")
        # int8 makes it practical without a graphics card
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        logger.info("Model loaded successfully")
    
    def load_audio(self, audio_path: str) -> np.ndarray:
        """Decode a media file to the 16 kHz mono float32 samples Whisper expects."""
        result = subprocess.run(
            [
                self.ffmpeg_path, "-nostdin", "-i", str(audio_path),
                "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le",
                "-ar", str(SAMPLE_RATE), "-",
            ],
            capture_output=True,
        )
        if result.returncode != 0:
            error = result.stderr.decode("utf-8", "replace")[-500:]
            raise RuntimeError(f"FFmpeg could not read audio from {audio_path}: {error}")
        return np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768.0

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
            audio = self.load_audio(audio_path)
            found, info = self.model.transcribe(
                audio,
                language=language,
                word_timestamps=True,
                # Otherwise one unpunctuated passage makes Whisper drop punctuation
                # for the rest of a long video, and clips need sentence ends
                condition_on_previous_text=False
            )
            
            # The transcribing happens during this loop
            segments = []
            for segment in found:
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
            
            logger.info(f"Transcription complete. Found {len(segments)} segments")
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
