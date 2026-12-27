"""
Collects training data from YouTube's "most replayed" graphs: for each video,
the replay graph, the timed English captions, and a summary of the sound. No
video is downloaded, and the audio is deleted once it has been summarised.

Run with: python collect_replayed.py --videos 25
Safe to stop and rerun; videos already saved are skipped.
"""
import argparse
import json
import random
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yt_dlp

import config
from src.ffmpeg import load_audio
from src.sound import SoundRecogniser
from src.youtube_downloader import JS_RUNTIMES

OUTPUT_DIR = config.RAW_DATA_DIR / "replayed"
SOUND_DIR = OUTPUT_DIR / "sound"
# Clipzy is tried out on these, so it must never learn from them
TEST_VIDEOS = {
    "YMvYTUSez_0", "AwhBTrzzqeg", "lQ8SQ8BVBb8", "glBn5NDOHPg", "mUN7PFxtWuU", "zsvgRt6wQJs",
}
PODCASTS = [
    "Diary of a CEO", "Huberman Lab", "Jay Shetty On Purpose", "Lex Fridman",
    "Modern Wisdom Chris Williamson", "Rich Roll", "Mel Robbins", "Joe Rogan Experience",
    "Tim Ferriss Show", "My First Million", "Call Her Daddy", "Theo Von This Past Weekend",
    "Impact Theory Tom Bilyeu", "Lewis Howes School of Greatness", "What Now Trevor Noah",
    "Armchair Expert", "Conan O'Brien Needs a Friend", "Shawn Ryan Show",
    "Dwarkesh Patel", "All-In", "Simon Sinek A Bit of Optimism", "Ed Mylett",
    "SmartLess", "Good Hang Amy Poehler", "Club Shay Shay", "StarTalk Neil deGrasse Tyson",
]
SEARCHES = {
    "podcast": [f"{show} podcast full episode" for show in PODCASTS],
    "talk show": [
        "Jimmy Fallon Tonight Show interview", "Jimmy Fallon games celebrities",
        "Tonight Show Starring Jimmy Fallon extended interview", "Jimmy Fallon can't stop laughing",
        "Jimmy Kimmel Live interview", "Graham Norton Show best stories",
        "Late Show Stephen Colbert interview", "Late Night Seth Meyers interview",
        "James Corden Late Late Show", "Ellen Show interview", "Kelly Clarkson Show interview",
        "Drew Barrymore Show interview", "Hot Ones celebrity interview",
    ],
    "house tour": [
        "Architectural Digest Open Door celebrity home", "celebrity house tour",
        "mansion tour Enes Yilmazer", "luxury home tour million dollar", "tiny house tour",
        "Never Too Small apartment tour", "NYC apartment tour Caleb Simpson",
        "house makeover full renovation", "our new house tour family", "unique home tour",
    ],
    "vlog and travel": [
        "Casey Neistat vlog", "day in my life vlog", "Yes Theory adventure", "Drew Binsky travel",
        "first class flight review", "exploring Japan travel vlog", "Bald and Bankrupt travel",
        "van life travel vlog", "luxury hotel review", "wedding vlog",
    ],
    "food": [
        "Mark Wiens street food tour", "Gordon Ramsay cooking", "Joshua Weissman",
        "Babish cooking", "Best Ever Food Review Show", "Nick DiGiovanni cooking",
        "Bon Appetit test kitchen", "Epicurious chef challenge", "Mythical Kitchen",
        "Eater restaurant documentary",
    ],
    "challenge": [
        "MrBeast challenge", "Dude Perfect", "Good Mythical Morning", "Ryan Trahan challenge",
        "Mark Rober", "Beta Squad challenge", "Sidemen challenge", "Airrack challenge",
        "Smosh try not to laugh", "Vanity Fair lie detector test",
    ],
}
MIN_SECONDS, MAX_SECONDS = 7 * 60, 3 * 60 * 60
MIN_PODCAST_SECONDS = 20 * 60  # shorter ones are usually clips
MIN_WORDS_A_MINUTE = 60  # clips are picked by what is said
MIN_VIEWS = 100_000  # the graph is noisy on videos few people watched
MAX_PER_CHANNEL = 3
MAX_FAILURES_IN_A_ROW = 4
OPTIONS = {"quiet": True, "no_warnings": True, "js_runtimes": JS_RUNTIMES, "skip_download": True}


def search(query):
    with yt_dlp.YoutubeDL({**OPTIONS, "extract_flat": True}) as ydl:
        return ydl.extract_info(f"ytsearch15:{query}", download=False)["entries"]


def find_videos(category):
    """Return suitable videos, interleaved so every search gets a turn."""
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(search, SEARCHES[category]))
    shortest = MIN_PODCAST_SECONDS if category == "podcast" else MIN_SECONDS
    seen, per_channel, videos = set(), {}, []
    for rank in range(15):
        for entries in results:
            if rank >= len(entries):
                continue
            video = entries[rank]
            channel = video.get("channel_id")
            if (
                video["id"] in seen
                or video["id"] in TEST_VIDEOS
                or not shortest <= (video.get("duration") or 0) <= MAX_SECONDS
                or (video.get("view_count") or 0) < MIN_VIEWS
                or per_channel.get(channel, 0) >= MAX_PER_CHANNEL
            ):
                continue
            seen.add(video["id"])
            per_channel[channel] = per_channel.get(channel, 0) + 1
            videos.append(video["id"])
    return videos


def read_words(captions):
    """Convert YouTube's json3 captions to [start_seconds, text] pairs."""
    words = []
    for event in captions.get("events", []):
        pieces = [s for s in event.get("segs", []) if s.get("utf8", "").strip()]
        start = event.get("tStartMs", 0)
        for piece in pieces:
            tokens = piece["utf8"].split()
            offset = piece.get("tOffsetMs", 0)
            # Human-written captions time whole lines, so spread the words out
            step = event.get("dDurationMs", 0) / len(tokens) if len(pieces) == 1 else 0
            for i, token in enumerate(tokens):
                words.append([round((start + offset + i * step) / 1000, 2), token])
    return words


def collect(video_id):
    """Fetch one video. Returns None if it lacks a graph or English captions."""
    with yt_dlp.YoutubeDL(OPTIONS) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        if not info.get("heatmap") or not (info.get("language") or "en").startswith("en"):
            return None
        automatic = info.get("automatic_captions") or {}
        tracks = next((automatic[k] for k in ("en-orig", "en") if k in automatic), None)
        url = next((t["url"] for t in tracks or [] if t["ext"] == "json3"), None)
        if not url:
            return None
        words = read_words(json.loads(ydl.urlopen(url).read()))
    return {
        "id": video_id,
        "title": info["title"],
        "channel": info.get("channel"),
        "duration": info["duration"],
        "views": info.get("view_count"),
        "chapters": info.get("chapters"),
        "heatmap": [[h["start_time"], h["end_time"], h["value"]] for h in info["heatmap"]],
        "words": words,
    }


def collect_sound(video_id, recogniser):
    """Summarise a video's sound, keeping only the summary."""
    with tempfile.TemporaryDirectory() as folder:
        options = {
            **OPTIONS,
            "skip_download": False,
            "noprogress": True,
            # The original language comes first; low quality is enough
            "format": "bestaudio[abr<60]/bestaudio",
            "outtmpl": f"{folder}/audio.%(ext)s",
        }
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}")
            audio = load_audio(ydl.prepare_filename(info))
    np.savez_compressed(SOUND_DIR / f"{video_id}.npz", **recogniser.listen(audio))


def collect_missing_sound():
    SOUND_DIR.mkdir(exist_ok=True)
    missing = [
        path.stem for path in OUTPUT_DIR.glob("*.json")
        if not (SOUND_DIR / f"{path.stem}.npz").exists()
    ]
    recogniser = SoundRecogniser()
    failures = 0
    for i, video_id in enumerate(missing, 1):
        try:
            collect_sound(video_id, recogniser)
            failures = 0
            print(f"sound {i}/{len(missing)}", flush=True)
        except Exception as error:
            failures += 1
            print(f"{video_id} sound failed: {str(error)[:200]}", flush=True)
            if failures == MAX_FAILURES_IN_A_ROW:
                print("YouTube may be refusing requests. Stopping; try again later.")
                return
            time.sleep(15 * failures)
        time.sleep(random.uniform(1, 3))


def category_of(data):
    return data.get("category", "podcast")  # the first ones saved were all podcasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=int, default=25, help="videos to have of each kind")
    target = parser.parse_args().videos
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    saved = Counter(
        category_of(json.loads(path.read_text(encoding="utf-8")))
        for path in OUTPUT_DIR.glob("*.json")
    )
    failures = 0
    for category in SEARCHES:
        if saved[category] >= target:
            continue
        videos = find_videos(category)
        print(f"{category}: {len(videos)} found, {saved[category]} already saved", flush=True)
        for video_id in videos:
            path = OUTPUT_DIR / f"{video_id}.json"
            if saved[category] >= target:
                break
            if path.exists():
                continue
            try:
                data = collect(video_id)
                failures = 0
            except Exception as error:
                failures += 1
                print(f"{video_id} failed: {str(error)[:200]}", flush=True)
                if failures == MAX_FAILURES_IN_A_ROW:
                    print("YouTube may be refusing requests. Stopping; try again later.")
                    return
                time.sleep(15 * failures)
                continue
            if data and len(data["words"]) >= MIN_WORDS_A_MINUTE * data["duration"] / 60:
                path.write_text(json.dumps({**data, "category": category}), encoding="utf-8")
                saved[category] += 1
                print(f"{category} {saved[category]}/{target} {ascii(data['channel'])}: "
                      f"{ascii(data['title'][:60])}", flush=True)
            else:
                print(f"{video_id} skipped: no replay graph, or too little English speech", flush=True)
            time.sleep(random.uniform(2, 4))
    print(f"Finished: {dict(saved)}")
    collect_missing_sound()


if __name__ == "__main__":
    main()
