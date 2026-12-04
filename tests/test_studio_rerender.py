"""Studio editor re-render: source finding, re-cut, cam detection, YouTube client choice."""
import json
import os
import time

import pytest

import clipper.pipeline as P
import clipper.downloader as D


# ---------------------------------------------------------------- YouTube clients
def test_youtube_uses_ytdlp_defaults_unless_configured(monkeypatch):
    monkeypatch.setattr(D, "load_config", lambda: {"download": {}})
    cmd = D.get_ytdlp_cmd("https://www.youtube.com/watch?v=abcdefghijk")
    assert not any("player_client" in c for c in cmd)
    cmd = D.get_ytdlp_cmd("https://www.youtube.com/watch?v=abcdefghijk", player_client="tv")
    assert "youtube:player_client=tv" in cmd


def test_no_removed_youtube_clients():
    for c in D.YOUTUBE_CLIENT_CANDIDATES:
        for gone in ("tv_embedded", "android_creator", "ios_creator"):
            assert gone not in c
    assert D.YOUTUBE_CLIENT_CANDIDATES[0] == ""


def test_cached_removed_client_is_ignored(tmp_path, monkeypatch):
    url = "https://www.youtube.com/watch?v=abcdefghijk"
    vod_dir = tmp_path / D.get_vod_id(url)
    vod_dir.mkdir()
    (vod_dir / "video_client.json").write_text(json.dumps(
        {"client": "tv_embedded,android_creator,android", "height": 1080, "target": 1080, "at": time.time()}))
    probed = []

    class R:
        returncode, stderr = 0, ""
        stdout = json.dumps({"formats": [{"vcodec": "avc1", "height": 1080}]})

    monkeypatch.setattr(D, "load_config", lambda: {"download": {}})
    monkeypatch.setattr(D.subprocess, "run", lambda cmd, **k: probed.append(cmd) or R())
    client, h = D.pick_youtube_client(url, 1080, str(tmp_path))
    assert probed, "stale cache with a removed client must be re-probed"
    assert client is None and h == 1080


# ---------------------------------------------------------------- live buffer finding
def _mk(path, size=2 * 1024 * 1024, mtime=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\0" * size)
    if mtime:
        os.utime(path, (mtime, mtime))


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("clipper.detection.get_media_duration_seconds", lambda p: 10_000.0)
    return tmp_path


def test_live_buffer_matches_its_own_stream_only(in_tmp):
    _mk("downloads/live_buffer/yt_OIeLbmyraRQ/live_stream.ts")
    _mk("downloads/live_buffer/yt_hwSg39yIBGU/live_stream.ts")
    clip = {"filename": "live_yt_OIeLb_213921_1593s.mp4", "start_seconds": 1593, "end_seconds": 1640}
    buf = P._live_buffer_for_clip(clip, 1640)
    assert buf and "yt_OIeLbmyraRQ" in buf


def test_live_buffer_never_guesses(in_tmp):
    # no matching folder -> None (old code fell back to ANY live_stream.ts)
    _mk("downloads/live_buffer/yt_hwSg39yIBGU/live_stream.ts")
    assert P._live_buffer_for_clip({"filename": "live_yt_OIeLb_213921_1593s.mp4"}, 1640) is None
    # two folders with the same 8-char prefix -> ambiguous -> None
    _mk("downloads/live_buffer/twitch_aaaa/live_stream.ts")
    _mk("downloads/live_buffer/twitch_aabb/live_stream.ts")
    assert P._live_buffer_for_clip({"filename": "live_twitch__120000_50s.mp4"}, 60) is None


def test_live_buffer_picks_recording_active_at_clip_time(in_tmp):
    now = time.time()
    d = "downloads/live_buffer/yt_OIeLbmyraRQ"
    _mk(f"{d}/live_stream_prev_1.ts", mtime=now - 5000)   # older stream, ended before the clip
    _mk(f"{d}/live_stream_prev_2.ts", mtime=now - 1000)   # recording that held the clip
    _mk(f"{d}/live_stream.ts", mtime=now)                 # newer recording after rotation
    clip = {"buffer_file": os.path.abspath(f"{d}/live_stream.ts"), "created_at": now - 3000}
    assert P._live_buffer_for_clip(clip, 100).endswith("live_stream_prev_2.ts")


def test_live_buffer_too_short_is_refused(in_tmp, monkeypatch):
    _mk("downloads/live_buffer/yt_OIeLbmyraRQ/live_stream.ts")
    monkeypatch.setattr("clipper.detection.get_media_duration_seconds", lambda p: 100.0)
    assert P._live_buffer_for_clip({"stream_id": "yt_OIeLbmyraRQ"}, 500) is None


# ---------------------------------------------------------------- re-cut
@pytest.fixture
def cuts(monkeypatch):
    calls = []

    def fake_cut(src, a, b, out, use_cpu=False, job_id=None):
        calls.append((src, round(a, 2), round(b, 2)))
        _mk(out, size=4096)
    monkeypatch.setattr(P, "cut_rough_clip", fake_cut)
    monkeypatch.setattr(P, "video_height", lambda p: 0 if str(p).endswith((".wav", ".m4a", ".webm_audio")) else 1080)
    return calls


def test_shorten_trims_the_rough_clip(tmp_path, cuts):
    rough = str(tmp_path / "rough_01.mp4"); _mk(rough, 4096)
    P._recut_rough({"start_seconds": 100, "end_seconds": 160}, 110, 150, rough, False)
    assert cuts == [(rough, 10.0, 50.0)]


def test_extend_never_cuts_from_audio_only_job_file(tmp_path, cuts, monkeypatch):
    rough = str(tmp_path / "rough_01.mp4"); _mk(rough, 4096)
    audio = str(tmp_path / "audio.wav"); _mk(audio, 4096)
    sec = str(tmp_path / "sec.mp4"); _mk(sec, 4096)
    monkeypatch.setattr(P, "download_video_section", lambda *a, **k: (sec, 3.0))
    P._recut_rough({"start_seconds": 100, "end_seconds": 160}, 90, 170, rough, False,
                   source_video=audio, vod_input="https://www.youtube.com/watch?v=abcdefghijk")
    assert cuts == [(sec, 3.0, 83.0)]


def test_extend_live_without_buffer_raises_and_keeps_rough(tmp_path, cuts, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rough = str(tmp_path / "rough_01.mp4"); _mk(rough, 4096)
    with pytest.raises(RuntimeError):
        P._recut_rough({"filename": "live_yt_OIeLb_213921_1593s.mp4", "start_seconds": 1593,
                        "end_seconds": 1640}, 1580, 1660, rough, False)
    assert os.path.getsize(rough) == 4096 and cuts == []


# ---------------------------------------------------------------- cam detection on re-render
@pytest.fixture
def light_rerender(tmp_path, monkeypatch):
    rough = tmp_path / "rough_01.mp4"; _mk(str(rough), 4096)
    seen = {"detect": 0, "layout": None, "facecam": None}

    def det(path):
        seen["detect"] += 1
        return {"found": True, "cams": [{"rect": [0, 0, 400, 300]}], "layout": "split",
                "stream_type": "gaming_facecam"}

    def render(rough, ass, out, **k):
        seen["layout"], seen["facecam"] = k.get("layout"), k.get("facecam_info")
        _mk(out, 4096)
    monkeypatch.setattr(P, "detect_facecam", det)
    monkeypatch.setattr(P, "transcribe_clip", lambda *a, **k: [(0.0, 0.5, "hi")])
    monkeypatch.setattr(P, "render_vertical_clip", render)
    monkeypatch.setattr(P, "perform_qc_check", lambda *a, **k: {"status": "PASS"})
    monkeypatch.setattr(P, "generate_platform_metadata", lambda **k: {})
    monkeypatch.setattr(P, "video_height", lambda p: 1080)
    clip = {"path": str(tmp_path / "clip_01.mp4"), "index": 1, "start_seconds": 0, "end_seconds": 30,
            "rough_path": str(rough), "ass_path": str(tmp_path / "cap_01.ass")}
    return clip, seen


def test_old_clip_without_cam_info_gets_detected(light_rerender):
    clip, seen = light_rerender
    P.rerender_clip(clip, layout="split")
    assert seen["detect"] == 1 and seen["layout"] == "split"


def test_user_drawn_cam_is_not_overwritten_by_detection(light_rerender):
    clip, seen = light_rerender
    P.rerender_clip(clip, layout="split", custom_cam=[10, 20, 300, 200])
    assert seen["detect"] == 0
    assert seen["facecam"]["custom_cam"] == [10, 20, 300, 200]


def test_user_removed_cam_means_no_detection(light_rerender):
    clip, seen = light_rerender
    P.rerender_clip(clip, layout="split", custom_cam=None)
    assert seen["detect"] == 0 and seen["layout"] == "gameplay"


def test_cleared_hook_stays_cleared(light_rerender, monkeypatch):
    clip, seen = light_rerender
    got = {}
    monkeypatch.setattr(P, "make_ass", lambda words, ass, **k: got.update(k) or ass)
    clip["hook_title"] = "OLD HOOK"
    P.rerender_clip(clip, layout="gameplay", hook_title="")
    assert got["hook_title"] == ""


def test_failed_render_keeps_old_clip(light_rerender, monkeypatch):
    clip, seen = light_rerender
    _mk(clip["path"], 5000)

    def boom(*a, **k):
        _mk(a[2], 10)  # half-written file
        raise RuntimeError("ffmpeg died")
    monkeypatch.setattr(P, "render_vertical_clip", boom)
    with pytest.raises(RuntimeError):
        P.rerender_clip(clip, layout="gameplay")
    assert os.path.getsize(clip["path"]) == 5000
    assert not os.path.exists(os.path.splitext(clip["path"])[0] + ".rendering.mp4")


def test_rerender_moves_thumbnail_next_to_clip(light_rerender, monkeypatch):
    """The renderer writes <out>.jpg beside its temp file; after the swap the
    clip's own .jpg must be the new one and no .rendering.jpg may be left behind."""
    clip, seen = light_rerender
    base = os.path.splitext(clip["path"])[0]
    _mk(base + ".jpg", 111)  # old thumbnail

    def fake_render(*a, **k):
        out = a[2]
        _mk(out, 4000)
        _mk(os.path.splitext(out)[0] + ".jpg", 222)
        return out
    monkeypatch.setattr(P, "render_vertical_clip", fake_render)
    P.rerender_clip(clip, layout="gameplay")
    assert os.path.getsize(base + ".jpg") == 222
    assert not os.path.exists(base + ".rendering.jpg")


def test_live_buffer_says_why_it_found_nothing(in_tmp, monkeypatch):
    why = []
    assert P._live_buffer_for_clip({"stream_id": "yt_gone"}, 10, why) is None
    assert why == ["the stream recording folder for this clip is gone"]
    _mk("downloads/live_buffer/yt_short/live_stream.ts")
    monkeypatch.setattr("clipper.detection.get_media_duration_seconds", lambda p: 100.0)
    why = []
    assert P._live_buffer_for_clip({"stream_id": "yt_short"}, 500, why) is None
    assert "shorter" in why[0]


def test_editor_filmstrip_reports_what_can_be_done(in_tmp, monkeypatch):
    """A live clip whose recording is gone can only be shortened; n=0 answers without frames."""
    import server
    rough = in_tmp / "r.mp4"
    _mk(str(rough))
    clip = {"filename": "live_yt_gone_120000_100s.mp4", "stream_id": "yt_gone",
            "rough_path": str(rough), "start_seconds": 100.0, "end_seconds": 160.0}
    monkeypatch.setattr(server, "_editor_clip", lambda ref: (clip, None))
    monkeypatch.setattr(server, "EDITOR_CACHE", str(in_tmp / "cache"))
    r = server.editor_filmstrip(server.EditorRef(live=clip["filename"], start=0, end=500, n=0))
    assert r["source"] == "clip_only" and r["can_extend"] is False
    assert "gone" in r["reason"] and r["frames"] == []
    # a VOD with a link can always be extended (the extra part is downloaded)
    vclip = dict(clip, filename="clip_01.mp4", stream_id=None, vod_input="https://youtu.be/abc")
    monkeypatch.setattr(server, "_editor_clip", lambda ref: (vclip, {"vod_input": "https://youtu.be/abc"}))
    r = server.editor_filmstrip(server.EditorRef(job_id="j", idx=0, start=0, end=500, n=0))
    assert r["can_extend"] is True


def test_drawn_cam_box_sets_the_cam_section_shape():
    """A drawn cam box of any shape: the cam section takes that shape (within 360..800)."""
    from clipper.cutter import plan_cam_band, cam_band_for_box
    assert cam_band_for_box(400, 300) == 800          # 4:3 -> 810, capped at 800
    assert cam_band_for_box(640, 360) == 608          # 16:9 (607.5 -> 608)
    assert cam_band_for_box(900, 200) == 360          # very wide -> minimum
    info = {"frame_size": (1920, 1080), "cams": [{"rect": [0, 0, 300, 200]}], "custom_cam": [10, 10, 640, 360]}
    assert plan_cam_band("split", info, 1.5) == 608
