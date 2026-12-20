"""
Checks the server stays responsive while making reels, using a fake generator.
Run with: python test_server_busy.py
"""
import json
import threading
import time
import urllib.request
from unittest.mock import patch

import uvicorn


class SlowGenerator:
    running = 0
    most_running = 0

    def generate_reels(self, **kwargs):
        cls = SlowGenerator
        cls.running += 1
        cls.most_running = max(cls.most_running, cls.running)
        time.sleep(1.5)
        cls.running -= 1
        return [{"reel_path": "output/x.mp4", "start_time": 0, "end_time": 20,
                 "duration": 20, "viral_score": 0.5, "text": "hi"}]


def test_health_answers_and_requests_take_turns():
    with patch("src.reel_generator.ReelGenerator", SlowGenerator):
        from backend.app import app

    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    server_thread = threading.Thread(target=server.run)
    server_thread.start()
    try:
        while not server.started:
            assert server_thread.is_alive(), "server did not start"
            time.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        statuses = []

        def generate():
            request = urllib.request.Request(
                f"{base}/generate",
                data=json.dumps({"youtube_url": "https://www.youtube.com/watch?v=x"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                statuses.append(response.status)

        threads = [threading.Thread(target=generate) for _ in range(2)]
        for thread in threads:
            thread.start()
        while SlowGenerator.running == 0 and any(t.is_alive() for t in threads):
            time.sleep(0.02)
        with urllib.request.urlopen(f"{base}/health", timeout=1) as response:
            assert response.status == 200
        assert SlowGenerator.running == 1  # answered while still generating
        for thread in threads:
            thread.join()
    finally:
        server.should_exit = True
        server_thread.join()

    assert statuses == [200, 200]
    assert SlowGenerator.most_running == 1


if __name__ == "__main__":
    test_health_answers_and_requests_take_turns()
    print("PASS test_health_answers_and_requests_take_turns")
