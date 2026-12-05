"""Live clips show the real stream title and channel instead of the stream id."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from clipper import stream_info


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(stream_info, "CACHE_PATH", str(tmp_path / "stream_info.json"))
    monkeypatch.setattr(stream_info, "_cache", None)
    return tmp_path


def test_url_rebuilt_from_youtube_id():
    assert stream_info.url_for("yt_abcdeHWSG3x") == "https://www.youtube.com/watch?v=abcdeHWSG3x"
    assert stream_info.url_for("twitch_httpstwitch.tvjynxzi") == ""


def test_title_looked_up_once_and_cached(cache, monkeypatch):
    calls = []

    def fake_lookup(url):
        calls.append(url)
        return {"title": "GTA 6 FIRST DAY 2026-11-20 20:56", "channel": "IShowSpeed", "thumbnail": "t.jpg"}

    monkeypatch.setattr(stream_info, "lookup", lambda u: {**fake_lookup(u), "title": stream_info._clean_title(fake_lookup(u)["title"])})
    stream_info.ensure("yt_abcdeHWSG3x", wait=True)
    d = stream_info.describe("yt_abcdeHWSG3x")
    assert d["stream_title"] == "GTA 6 FIRST DAY"  # yt-dlp's date suffix removed
    assert d["stream_channel"] == "IShowSpeed"
    assert d["stream_url"].endswith("v=abcdeHWSG3x")
    n = len(calls)
    stream_info.ensure("yt_abcdeHWSG3x", wait=True)
    assert len(calls) == n  # known already: no second lookup
    # survives a restart
    stream_info._cache = None
    assert stream_info.get("yt_abcdeHWSG3x")["title"] == "GTA 6 FIRST DAY"


def test_failed_lookup_waits_before_retry(cache, monkeypatch):
    calls = []

    def boom(url):
        calls.append(url)
        raise OSError("offline")

    monkeypatch.setattr(stream_info, "lookup", boom)
    stream_info.ensure("twitch_x", "https://twitch.tv/jynxzi", wait=True)
    stream_info.ensure("twitch_x", "https://twitch.tv/jynxzi", wait=True)
    assert len(calls) == 1
    d = stream_info.describe("twitch_x")
    assert d["stream_title"] == ""  # no made-up title
    assert d["stream_channel"] == "jynxzi"  # channel from the link


def test_server_attaches_title_to_old_clip(cache, monkeypatch):
    import server
    monkeypatch.setattr(stream_info, "lookup", lambda u: {"title": "Speed in Brazil", "channel": "IShowSpeed"})
    # an older clip: no stream_id / stream_url saved, only the recording path
    clip = {"filename": "live_yt_abcde_203000_10s.mp4",
            "buffer_file": "C:\\clip\\downloads\\live_buffer\\yt_abcdeHWSG3x\\live_stream.ts"}
    stream_info.ensure("yt_abcdeHWSG3x", wait=True)
    server._attach_stream_info(clip, "clips/live/2026-11-20/x_metadata.json")
    assert clip["stream_id"] == "yt_abcdeHWSG3x"
    assert clip["stream_title"] == "Speed in Brazil"
    assert clip["stream_channel"] == "IShowSpeed"
    assert clip["stream_url"] == "https://www.youtube.com/watch?v=abcdeHWSG3x"


def test_dated_folder_is_not_a_stream_id():
    import server
    assert server._live_stream_id({}, "clips/live/2026-11-20/a_metadata.json") == ""
    assert server._live_stream_id({}, "clips/live/yt_fakespeed/a_metadata.json") == "yt_fakespeed"


def test_live_clip_keep_and_undo(tmp_path, monkeypatch):
    import json
    import server
    from starlette.testclient import TestClient
    day = tmp_path / "clips" / "live" / "2026-12-05"
    day.mkdir(parents=True)
    meta = day / "live_yt_abc_1_metadata.json"
    meta.write_text(json.dumps({"filename": "live_yt_abc_1.mp4", "hook_title": "x"}))
    monkeypatch.setattr(server, "ROOT", str(tmp_path))
    c = TestClient(server.app)
    assert c.post("/api/live/clips/live_yt_abc_1.mp4/status", json={"status": "KEPT"}).status_code == 200
    assert json.loads(meta.read_text())["status"] == "KEPT"
    c.post("/api/live/clips/live_yt_abc_1.mp4/status", json={"status": "PENDING"})
    assert json.loads(meta.read_text())["status"] == "PENDING"
    assert c.post("/api/live/clips/nope.mp4/status", json={"status": "KEPT"}).status_code == 404
    assert c.post("/api/live/clips/live_yt_abc_1.mp4/status", json={"status": "MAYBE"}).status_code == 400
