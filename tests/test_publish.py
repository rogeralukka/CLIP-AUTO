"""Multi-account publishing: sign-ins, routing, the safety rules and the upload calls (all HTTP mocked)."""
import json
import os
import time

import pytest

import clipper.social as SO
import clipper.social_auth as SA


@pytest.fixture
def pub(tmp_path, monkeypatch):
    cfg = tmp_path / "config"
    tok = cfg / "tokens"
    tok.mkdir(parents=True)
    monkeypatch.setattr(SO, "CONFIG_DIR", str(cfg))
    monkeypatch.setattr(SO, "TOKENS_DIR", str(tok))
    monkeypatch.setattr(SO, "ACCOUNTS_FILE", str(cfg / "social_accounts.yaml"))
    monkeypatch.setattr(SO, "SCHEDULE_QUEUE_FILE", str(cfg / "scheduled_posts.json"))
    monkeypatch.setattr(SO, "CLIENT_SECRET_FILE", str(cfg / "yt.json"))
    monkeypatch.setattr(SA, "TOKENS_DIR", str(tok))
    monkeypatch.setattr(SA, "APPS_FILE", str(tok / "apps.json"))
    SA._PENDING.clear()
    # uploads must never really run in tests
    monkeypatch.setattr(SO.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})())
    clips = tmp_path / "clips"
    clips.mkdir()

    def clip(name):
        p = clips / name
        p.write_bytes(b"\0" * 1000)
        return str(p)
    return {"clip": clip, "tmp": tmp_path}


def _acc(name, platforms=("youtube", "tiktok"), streamers=(), **extra):
    return SO.upsert_account(None if not extra.get("id") else extra["id"], {
        "name": name, "max_clips_per_day": extra.get("cap", 6), "streamers": list(streamers),
        "platforms": {p: {"enabled": True, "handle": ""} for p in platforms},
        **{k: v for k, v in extra.items() if k in ("tiktok_mode",)}})


def _connect(aid, platform, **creds):
    SO.save_credentials(aid, platform, creds or {"access_token": "t"})


# ---------------- safety rules ----------------

def test_same_moment_twice_on_one_platform_is_blocked(pub):
    a = SO.upsert_account("a1", {"name": "Speed A", "platforms": {"tiktok": {"enabled": True}}})
    b = SO.upsert_account("b1", {"name": "Speed B", "platforms": {"tiktok": {"enabled": True}}})
    src = {"job": "j1", "start": 100.0, "end": 160.0}
    SO.schedule_clip_to_account(a, pub["clip"]("c1.mp4"), source=src)
    # a different render of the same moment, to another account, same platform
    with pytest.raises(ValueError, match="already planned"):
        SO.schedule_clip_to_account(b, pub["clip"]("c1_v2.mp4"), source={"job": "j1", "start": 110.0, "end": 150.0})
    # a different moment of the same stream is fine
    SO.schedule_clip_to_account(b, pub["clip"]("c2.mp4"), source={"job": "j1", "start": 400.0, "end": 440.0})


def test_same_moment_on_a_different_platform_is_allowed(pub):
    SO.upsert_account("a1", {"name": "TT", "platforms": {"tiktok": {"enabled": True}}})
    SO.upsert_account("b1", {"name": "YT", "platforms": {"youtube": {"enabled": True}}})
    src = {"job": "j1", "start": 100.0, "end": 160.0}
    SO.schedule_clip_to_account("a1", pub["clip"]("c1.mp4"), source=src)
    SO.schedule_clip_to_account("b1", pub["clip"]("c1b.mp4"), source=src)


def test_unaudited_tiktok_stops_at_five_accounts_a_day(pub):
    day = time.strftime("%Y-%m-%d", time.localtime(time.time() + 86400))
    for i in range(6):
        aid = SO.upsert_account(f"a{i}", {"name": f"Acc {i}", "platforms": {"tiktok": {"enabled": True}}})
        _connect(aid, "tiktok", access_token="t", refresh_token="r")
        e = SO.schedule_clip_to_account(aid, pub["clip"](f"c{i}.mp4"), mode="auto", target_time_iso=f"{day}T12:0{i}:00")
        st = e["platforms"]["tiktok"]
        if i < 5:
            assert st["status"] == SO.UPLOADING
        else:
            assert st["status"] == SO.PLANNED and "5 accounts a day" in st["note"]


def test_tiktok_daily_cap_per_account(pub):
    aid = SO.upsert_account("a1", {"name": "Busy", "max_clips_per_day": 20, "platforms": {"tiktok": {"enabled": True}},
                                   "schedule_slots": [f"{h:02d}:00" for h in range(0, 24)]})
    day = time.strftime("%Y-%m-%d", time.localtime(time.time() + 2 * 86400))
    for i in range(15):
        SO.schedule_clip_to_account(aid, pub["clip"](f"c{i}.mp4"), target_time_iso=f"{day}T{i:02d}:00:00")
    with pytest.raises(ValueError, match="15 posts a day"):
        SO.schedule_clip_to_account(aid, pub["clip"]("c99.mp4"), target_time_iso=f"{day}T20:00:00")


# ---------------- routing ----------------

def test_auto_plan_routes_by_streamer(pub):
    SO.upsert_account("speed", {"name": "Speed clips", "streamers": ["IShowSpeed", "speed"],
                                "platforms": {"youtube": {"enabled": True}}})
    SO.upsert_account("kai", {"name": "Kai clips", "streamers": "Kai Cenat", "platforms": {"youtube": {"enabled": True}}})
    lib = [
        {"name": "s.mp4", "full_path": pub["clip"]("s.mp4"), "kept": True, "streamer": "IShowSpeed",
         "source": {"job": "j1", "start": 1, "end": 30}},
        {"name": "k.mp4", "full_path": pub["clip"]("k.mp4"), "kept": True, "streamer": "Kai Cenat",
         "source": {"job": "j2", "start": 1, "end": 30}},
        {"name": "x.mp4", "full_path": pub["clip"]("x.mp4"), "kept": True, "streamer": "xQc"},
        {"name": "r.mp4", "full_path": pub["clip"]("r.mp4"), "kept": False, "streamer": "speed"},
    ]
    r = SO.auto_plan(lib, mode="plan")
    got = {p["clip"]: p["account"] for p in r["planned"]}
    assert got == {"s.mp4": "Speed clips", "k.mp4": "Kai clips"}
    assert any("xQc" in s["why"] for s in r["skipped"])          # no account for that streamer
    assert "r.mp4" not in got                                     # not kept -> not auto-posted


def test_streamer_from_url():
    assert SO.streamer_from_url("https://www.twitch.tv/kaicenat") == "kaicenat"
    assert SO.streamer_from_url("https://kick.com/adinross") == "adinross"
    assert SO.streamer_from_url("https://www.twitch.tv/videos/123") == ""
    assert SO.streamer_from_url("https://www.youtube.com/@IShowSpeed/live") == "IShowSpeed"


# ---------------- sign-ins ----------------

def test_tiktok_connect_and_refresh(pub, monkeypatch):
    SA.save_app("tiktok", {"client_key": "ck", "client_secret": "cs"})
    aid = SO.upsert_account("a1", {"name": "A", "platforms": {"tiktok": {"enabled": True}}})
    url = SA.tiktok_login_url(aid, "http://localhost:8765")
    assert "client_key=ck" in url and "video.publish" in url
    state = url.split("state=")[1]
    calls = []

    def fake_post(u, data):
        calls.append(data)
        return {"access_token": f"at{len(calls)}", "refresh_token": "rt", "open_id": "o",
                "expires_in": 86400, "refresh_expires_in": 31536000}
    monkeypatch.setattr(SA, "_post_form", fake_post)
    monkeypatch.setattr("requests.get", lambda *a, **k: type("R", (), {"json": lambda s: {"data": {"user": {"username": "speedclips"}}}})())
    r = SA.finish_tiktok(state, "CODE")
    assert r["name"] == "@speedclips"
    c = SO.load_credentials(aid, "tiktok")
    assert c["access_token"] == "at1" and c["refresh_token"] == "rt"
    assert calls[0]["redirect_uri"] == "http://localhost:8765/api/social/oauth/tiktok/callback"
    # the same link can't be used twice
    with pytest.raises(ValueError):
        SA.finish_tiktok(state, "CODE")
    # near expiry -> refreshed with the refresh token
    c["expires_at"] = int(time.time()) + 60
    SO.save_credentials(aid, "tiktok", c)
    assert SA.refresh_tiktok(aid)
    assert calls[-1]["grant_type"] == "refresh_token"
    assert SO.load_credentials(aid, "tiktok")["access_token"] == "at2"


def test_meta_connect_saves_page_and_instagram(pub, monkeypatch):
    SA.save_app("meta", {"app_id": "1", "app_secret": "s"})
    aid = SO.upsert_account("a1", {"name": "A", "platforms": {"instagram": {"enabled": True}, "facebook": {"enabled": True}}})
    state = SA.meta_login_url(aid, "http://localhost:8765").split("state=")[1].split("&")[0]

    def fake_get(url, params):
        if url.endswith("/oauth/access_token"):
            return {"access_token": "LONG" if params.get("grant_type") else "SHORT", "expires_in": 5184000}
        return {"data": [{"id": "P1", "name": "Speed Page", "access_token": "PAGE",
                          "instagram_business_account": {"id": "IG1", "username": "speed.clips"}}]}
    monkeypatch.setattr(SA, "_get", fake_get)
    SA.finish_meta(state, "CODE")
    fb, ig = SO.load_credentials(aid, "facebook"), SO.load_credentials(aid, "instagram")
    assert fb["page_id"] == "P1" and fb["access_token"] == "PAGE"
    assert ig["ig_user_id"] == "IG1" and ig["access_token"] == "LONG" and ig["name"] == "@speed.clips"
    info = SO.connection_info(aid)
    assert info["instagram"]["connected"] and info["instagram"]["name"] == "@speed.clips"
    assert info["instagram"]["warn"] == ""          # 60 days left


def test_secrets_are_never_sent_back(pub):
    SA.save_app("tiktok", {"client_key": "ck", "client_secret": "SECRET"})
    SA.save_app("tiktok", {"client_secret": ""})            # empty box keeps the saved secret
    pub_view = json.dumps(SA.apps_public())
    assert "SECRET" not in pub_view and SA.load_apps()["tiktok"]["client_secret"] == "SECRET"


# ---------------- uploads ----------------

def test_tiktok_chunk_plan():
    assert SO._tiktok_chunks(3 * 1024 * 1024) == (3 * 1024 * 1024, 1)
    size = 150 * 1024 * 1024
    chunk, n = SO._tiktok_chunks(size)
    assert chunk == 10 * 1024 * 1024 and n == 15        # last part takes the rest


class _Resp:
    def __init__(self, data, code=200):
        self._d, self.status_code = data, code

    def json(self):
        return self._d


def test_tiktok_unaudited_posts_private(pub, monkeypatch):
    aid = SO.upsert_account("a1", {"name": "A", "platforms": {"tiktok": {"enabled": True}}})
    _connect(aid, "tiktok", access_token="t", refresh_token="r", expires_at=str(int(time.time()) + 80000))
    sent = {}

    def post(url, **k):
        if "creator_info" in url:
            return _Resp({"data": {"privacy_level_options": ["PUBLIC_TO_EVERYONE", "SELF_ONLY"]}, "error": {"code": "ok"}})
        if url.endswith("/video/init/"):
            sent.update(k["json"])
            return _Resp({"data": {"upload_url": "https://up", "publish_id": "p1"}, "error": {"code": "ok"}})
        return _Resp({"data": {"status": "PUBLISH_COMPLETE"}})
    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr("requests.put", lambda *a, **k: _Resp({}, 200))
    monkeypatch.setattr(SO.time, "sleep", lambda s: None)
    r = SO.upload_to_tiktok(aid, pub["clip"]("c.mp4"), "hi")
    assert sent["post_info"]["privacy_level"] == "SELF_ONLY"
    assert r["status"] == SO.UPLOADED_PRIVATE and "audit" in r["note"]


def test_youtube_private_lock_is_reported(pub, monkeypatch):
    class Req:
        def next_chunk(self):
            return None, {"id": "v1", "status": {"privacyStatus": "private"}}

    class Videos:
        def insert(self, **k):
            return Req()

    monkeypatch.setattr(SO, "_youtube_service", lambda aid: type("Y", (), {"videos": lambda s: Videos()})())
    import sys
    import types
    fake = types.ModuleType("googleapiclient.http")
    fake.MediaFileUpload = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.http", fake)
    r = SO.upload_to_youtube("a1", pub["clip"]("c.mp4"), "t", "d")
    assert r["status"] == SO.UPLOADED_PRIVATE and "audited" in r["note"]


def test_leftover_fake_accounts_removed(pub):
    SO.save_accounts({
        "acc_fake": {"name": "Kai Cenat Shorts Network", "platforms": {
            "youtube": {"enabled": True, "handle": "@kaidailyclips"}, "instagram": {"enabled": True, "handle": "@kaireels_daily"}}},
        "acc_real": {"name": "Speed clips", "platforms": {"youtube": {"enabled": True, "handle": "@speedclips"}}}})
    SO.save_schedule_queue([{"id": "p1", "account_id": "acc_fake"}, {"id": "p2", "account_id": "acc_real"}])
    assert set(SO.load_accounts()) == {"acc_real"}
    assert [p["id"] for p in SO.load_schedule_queue()] == ["p2"]


def test_fake_handle_with_real_login_is_kept(pub):
    SO.save_credentials("acc_x", "tiktok", {"access_token": "t"})
    SO.save_accounts({"acc_x": {"name": "Kai", "platforms": {"youtube": {"enabled": True, "handle": "@kaidailyclips"}}}})
    assert "acc_x" in SO.load_accounts()
