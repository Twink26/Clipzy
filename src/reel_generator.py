"""
Main reel generator module
Orchestrates the entire pipeline from YouTube URL to generated reels
"""
import logging
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

from src.youtube_downloader import YouTubeDownloader
from src.transcriber import Transcriber
from src.nlp_analyzer import NLPAnalyzer
from src.video_editor import VideoEditor
from src.dataset_processor import DatasetProcessor
from src.clip_edges import hold_ending, rank_by_edges
from src.ffmpeg import load_audio
from src.replay_model import ReplayModel
from src.sound import SoundRecogniser
from src.segmenter import build_captions, build_candidates, get_words, select_top_segments

import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReelGenerator:
    """Main class that orchestrates the reel generation pipeline"""

    def __init__(self):
        """Initialize reel generator with all required components"""
        logger.info("Initializing ReelGenerator...")

        self.youtube_downloader = YouTubeDownloader(
            output_dir=str(Path(config.DATA_DIR / "downloads"))
        )
        self.transcriber = Transcriber(model_name=config.WHISPER_MODEL)
        self.nlp_analyzer = NLPAnalyzer()
        self.video_editor = VideoEditor()
        self.dataset_processor = DatasetProcessor()

        self.replay_model = None
        self.sound_recogniser = None
        try:
            if Path(config.REPLAY_MODEL_PATH).exists():
                self.replay_model = ReplayModel()
                if self.replay_model.sound_columns:
                    self.sound_recogniser = SoundRecogniser()
                logger.info("Loaded replay model")
            elif Path(config.MODEL_PATH).exists():
                self.nlp_analyzer.load_model()
                logger.info("Loaded older model; run train_replayed.py for a better one")
            else:
                logger.warning("No trained model found.")
        except Exception as e:
            logger.warning(f"Could not load model: {str(e)}")

    def score_with_older_model(self, candidates: List[Dict]) -> List[Dict]:
        segments = []
        for candidate in candidates:
            try:
                viral_score = self.nlp_analyzer.predict_segment(
                    candidate["text"],
                    duration=candidate["duration"],
                    dataset_processor=self.dataset_processor
                )["viral_score"]
            except Exception as e:
                logger.warning(f"Error scoring segment at {candidate['start_time']}s: {e}")
                viral_score = 0.0
            segments.append({**candidate, "viral_score": viral_score})
        return segments

    def download_and_transcribe(self, youtube_url: str) -> Dict:
        logger.info(f"Processing YouTube URL: {youtube_url}")

        # Step 1: Download
        logger.info("Step 1: Downloading video...")
        video_info = self.youtube_downloader.download_video(youtube_url, audio_only=False)
        video_path = video_info['file_path']

        # Step 2: Transcribe
        logger.info("Step 2: Transcribing audio...")
        transcription = self.transcriber.transcribe(video_path, language=config.LANGUAGE)

        result = {
            'video_info': video_info,
            'video_path': video_path,
            'transcription': transcription,
            'sound': None
        }
        if self.sound_recogniser:
            logger.info("Listening for laughter, applause and music...")
            result['sound'] = self.sound_recogniser.listen(load_audio(video_path))

        logger.info(f"Transcription complete: {len(transcription['segments'])} segments")
        return result

    def detect_interesting_segments(
        self,
        transcription: Dict,
        num_segments: int = 5,
        min_duration: float = None,
        max_duration: float = None,
        sound: Dict = None
    ) -> List[Dict]:

        min_duration = min_duration or config.MIN_REEL_DURATION
        max_duration = max_duration or config.MAX_REEL_DURATION

        logger.info(f"Detecting interesting segments (min: {min_duration}s, max: {max_duration}s)...")

        candidates = build_candidates(
            transcription, min_duration, max_duration, every_edge=self.replay_model is not None
        )
        logger.info(f"Scoring {len(candidates)} candidate segments...")

        # No minimum score: scores only rank moments within one video
        if self.replay_model:
            segments = self.replay_model.score(
                candidates, transcription, self.dataset_processor, sound
            )
            words = get_words(transcription)
            reactions = sound["reactions"] if sound else None
            segments = rank_by_edges(
                segments, words, self.dataset_processor, min_duration, max_duration, reactions
            )
        else:
            segments = self.score_with_older_model(candidates)

        top_segments = select_top_segments(segments, num_segments)
        if self.replay_model:
            top_segments = [hold_ending(s, words, reactions, max_duration) for s in top_segments]

        logger.info(f"Returning {len(top_segments)} segments.")
        for s in top_segments:
            logger.info(
                f"Segment {s['start_time']:.1f}-{s['end_time']:.1f}s | "
                f"Score: {s['viral_score']:.3f}"
            )

        return top_segments

    def generate_reels(
        self,
        youtube_url: str,
        num_segments: int = 5,
        min_duration: float = None,
        max_duration: float = None,
        add_captions: bool = True
    ) -> List[Dict]:

        logger.info("=" * 60)
        logger.info("Starting Reel Generation Pipeline")
        logger.info("=" * 60)

        min_duration = min_duration or config.MIN_REEL_DURATION
        max_duration = max_duration or config.MAX_REEL_DURATION

        try:
            # Step 1: Download + transcribe
            video_data = self.download_and_transcribe(youtube_url)
            video_path = video_data["video_path"]
            transcription = video_data["transcription"]

            # Step 2: Detect segments
            segments = self.detect_interesting_segments(
                transcription,
                num_segments=num_segments,
                min_duration=min_duration,
                max_duration=max_duration,
                sound=video_data["sound"]
            )

            if not segments:
                logger.error("No interesting segments found!")
                return []

            # Step 3: Generate reels
            logger.info(f"Generating {len(segments)} reels...")
            reels = []

            for seg in tqdm(segments, desc="Creating reels"):
                reel_path = self.video_editor.create_reel(
                    video_path=video_path,
                    start_time=seg["start_time"],
                    end_time=seg["end_time"],
                    captions=build_captions(
                        transcription, seg["start_time"], seg["end_time"]
                    ) if add_captions else None
                )

                reels.append({
                    "reel_path": reel_path,
                    "start_time": seg["start_time"],
                    "end_time": seg["end_time"],
                    "duration": seg["duration"],
                    "viral_score": seg["viral_score"],
                    "text": seg["text"],
                })

            logger.info("Reel generation complete.")
            return reels

        except Exception as e:
            logger.error(f"Error in reel generation: {e}")
            raise
