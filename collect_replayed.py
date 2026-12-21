"""
Collects training data from YouTube's "most replayed" graphs: for each podcast,
the replay graph and the timed English captions. No video is downloaded.

Run with: python collect_replayed.py --videos 55
Safe to stop and rerun; podcasts already saved are skipped.
"""
import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import yt_dlp

import config
from src.youtube_downloader import JS_RUNTIMES

OUTPUT_DIR = config.RAW_DATA_DIR / "replayed"
SHOWS = [
    "Diary of a CEO", "Huberman Lab", "Jay Shetty On Purpose", "Lex Fridman",
    "Modern Wisdom Chris Williamson", "Rich Roll", "Mel Robbins", "Joe Rogan Experience",
    "Tim Ferriss Show", "My First Million", "Call Her Daddy", "Theo Von This Past Weekend",
    "Impact Theory Tom Bilyeu", "Lewis Howes School of Greatness", "What Now Trevor Noah",
    "Armchair Expert", "Conan O'Brien Needs a Friend", "Shawn Ryan Show",
    "Dwarkesh Patel", "All-In", "Simon Sinek A Bit of Optimism", "Ed Mylett",
    "SmartLess", "Good Hang Amy Poehler", "Club Shay Shay", "StarTalk Neil deGrasse Tyson",
]
MIN_SECONDS, MAX_SECONDS = 20 * 60, 3 * 60 * 60
MIN_VIEWS = 100_000  # the graph is noisy on videos few people watched
MAX_PER_CHANNEL = 3
MAX_FAILURES_IN_A_ROW = 4
OPTIONS = {"quiet": True, "no_warnings": True, "js_runtimes": JS_RUNTIMES, "skip_download": True}


def search(show):
    with yt_dlp.YoutubeDL({**OPTIONS, "extract_flat": True}) as ydl:
        return ydl.extract_info(f"ytsearch15:{show} podcast full episode", download=False)["entries"]


def find_videos():
    """Return suitable videos, interleaved so every show gets a turn."""
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(search, SHOWS))
    seen, per_channel, videos = set(), {}, []
    for rank in range(15):
        for entries in results:
            if rank >= len(entries):
                continue
            video = entries[rank]
            channel = video.get("channel_id")
            if (
                video["id"] in seen
                or not MIN_SECONDS <= (video.get("duration") or 0) <= MAX_SECONDS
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=int, default=55)
    target = parser.parse_args().videos
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    saved = len(list(OUTPUT_DIR.glob("*.json")))
    videos = find_videos()
    print(f"{len(videos)} suitable podcasts found, {saved} already saved", flush=True)
    failures = 0
    for video_id in videos:
        path = OUTPUT_DIR / f"{video_id}.json"
        if saved >= target:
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
                break
            time.sleep(15 * failures)
            continue
        if data and len(data["words"]) > 1000:
            path.write_text(json.dumps(data), encoding="utf-8")
            saved += 1
            print(f"{saved}/{target} {ascii(data['channel'])}: {len(data['words'])} words", flush=True)
        else:
            print(f"{video_id} skipped: no replay graph or English captions", flush=True)
        time.sleep(random.uniform(2, 4))
    print(f"Finished with {saved} podcasts")


if __name__ == "__main__":
    main()
