"""
YouTube video downloader module
"""
import os
import yt_dlp
from pathlib import Path
from typing import Optional, Dict
import logging

from src.ffmpeg import find_ffmpeg

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# YouTube serves most videos as separate video and audio streams, which yt-dlp
# merges. H.264 up to 1080p is preferred because reels are 1080 wide.
VIDEO_FORMAT = (
    "bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a]"
    "/bestvideo[height<=1080]+bestaudio/best"
)

# yt-dlp needs a JavaScript runtime for YouTube and only looks for Deno by default
JS_RUNTIMES = {"deno": {}, "node": {}}


class YouTubeDownloader:
    """Downloads YouTube videos and extracts metadata"""
    
    def __init__(self, output_dir: str = "data/downloads"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.download_progress_callback = None
    
    def download_video(self, url: str, audio_only: bool = False) -> Dict[str, any]:
        """
        Download video or audio from YouTube
        
        Args:
            url: YouTube video URL
            audio_only: If True, download only audio
            
        Returns:
            Dictionary with file path and metadata
        """
        try:
            # Configure yt-dlp options
            ydl_opts = {
                'outtmpl': str(self.output_dir / '%(title)s.%(ext)s'),
                'format': 'bestaudio/best' if audio_only else VIDEO_FORMAT,
                'merge_output_format': 'mp4',
                'ffmpeg_location': find_ffmpeg(),
                'js_runtimes': JS_RUNTIMES,
                'quiet': False,
                'no_warnings': False,
            }
            
            # Add progress hook if callback provided
            if self.download_progress_callback:
                def progress_hook(d):
                    if d['status'] == 'downloading':
                        if 'total_bytes' in d:
                            percent = (d['downloaded_bytes'] / d['total_bytes']) * 100
                            self.download_progress_callback(percent)
                    elif d['status'] == 'finished':
                        self.download_progress_callback(100.0)
                
                ydl_opts['progress_hooks'] = [progress_hook]
            
            if audio_only:
                ydl_opts['postprocessors'] = [{
                    'key': 'FFmpegExtractAudio',
                    'preferredcodec': 'mp3',
                    'preferredquality': '192',
                }]
            
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Extract info
                info = ydl.extract_info(url, download=True)
                
                # Get downloaded file path
                filename = info['requested_downloads'][0]['filepath']
                
                result = {
                    'file_path': filename,
                    'title': info.get('title', ''),
                    'duration': info.get('duration', 0),
                    'description': info.get('description', ''),
                    'uploader': info.get('uploader', ''),
                    'view_count': info.get('view_count', 0),
                    'like_count': info.get('like_count', 0),
                    'url': url,
                    'video_id': info.get('id', ''),
                }
                
                logger.info(f"Successfully downloaded: {result['title']}")
                return result
                
        except Exception as e:
            logger.error(f"Error downloading video: {str(e)}")
            raise
    
    def get_video_info(self, url: str) -> Dict[str, any]:
        """
        Get video information without downloading
        
        Args:
            url: YouTube video URL
            
        Returns:
            Dictionary with video metadata
        """
        try:
            ydl_opts = {'quiet': True, 'js_runtimes': JS_RUNTIMES}
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                return {
                    'title': info.get('title', ''),
                    'duration': info.get('duration', 0),
                    'description': info.get('description', ''),
                    'uploader': info.get('uploader', ''),
                    'view_count': info.get('view_count', 0),
                    'video_id': info.get('id', ''),
                }
        except Exception as e:
            logger.error(f"Error getting video info: {str(e)}")
            raise

