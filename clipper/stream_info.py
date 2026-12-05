"""Stream titles for live clips.

Live clips used to be grouped under the stream id ("Live Stream: HWSG3"). This looks up the real
stream title and channel once per stream and keeps them in data/stream_info.json, so the Studio
can show "Speed plays GTA 6 ..." by IShowSpeed instead.

YouTube: the oEmbed endpoint (fast, works after the stream ended too).
Twitch / Kick / anything else: yt-dlp, which only knows the title while the channel is live, so the
live clipper asks as soon as it starts. If nothing is found, the channel name from the link is used.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE_PATH = os.path.join(ROOT, "data", "stream_info.json")
RETRY_AFTER = 3600.0  # a failed lookup is tried again after an hour

_lock = threading.Lock()
_inflight: set = set()
_cache: Optional[Dict[str, Dict[str, Any]]] = None


def _load() -> Dict[str, Dict[str, Any]]:
    global _cache
    if _cache is None:
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            _cache = data if isinstance(data, dict) else {}
        except Exception:
            _cache = {}
    return _cache


def _save() -> None:
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        tmp = CACHE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_cache or {}, f, indent=2, ensure_ascii=False)
        os.replace(tmp, CACHE_PATH)
    except Exception as e:
        logger.debug(f"Could not save stream info: {e}")


def url_for(stream_id: str) -> str:
    """Best link we can rebuild from a stream id alone (YouTube ids are enough)."""
    sid = stream_id or ""
    m = re.fullmatch(r"yt_([0-9A-Za-z_-]{11})", sid)
    if m:
        return f"https://www.youtube.com/watch?v={m.group(1)}"
    return ""


def channel_from_url(url: str) -> str:
    m = re.search(r"(?:twitch\.tv|kick\.com)/([A-Za-z0-9_]+)", url or "")
    if m and m.group(1).lower() not in ("videos", "video", "clip", "clips"):
        return m.group(1)
    m = re.search(r"youtube\.com/@([A-Za-z0-9_.-]+)", url or "")
    return m.group(1) if m else ""


def _clean_title(t: str) -> str:
    t = (t or "").strip()
    # yt-dlp adds the date and time to live titles ("My stream 2026-11-20 20:56")
    return re.sub(r"\s+\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", "", t).strip()


def _youtube_oembed(url: str) -> Dict[str, Any]:
    req = urllib.request.Request(
        "https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(url, safe=""),
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=6) as resp:
        data = json.loads(resp.read().decode("utf-8", "replace"))
    return {"title": _clean_title(data.get("title") or ""), "channel": (data.get("author_name") or "").strip(),
            "thumbnail": data.get("thumbnail_url") or ""}


def _ytdlp(url: str) -> Dict[str, Any]:
    from .downloader import get_ytdlp_cmd
    cmd = get_ytdlp_cmd(url) + ["--skip-download", "--no-warnings", "--no-playlist",
                                "--print", "%(title)s\t%(channel,uploader)s\t%(thumbnail)s", url]
    flags = 0x08000000 if os.name == "nt" else 0  # no console window on Windows
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=45, creationflags=flags,
                         encoding="utf-8", errors="replace")
    line = next((ln for ln in (out.stdout or "").splitlines() if ln.strip()), "")
    parts = (line.split("\t") + ["", "", ""])[:3]
    clean = [("" if p.strip() in ("NA", "None") else p.strip()) for p in parts]
    return {"title": _clean_title(clean[0]), "channel": clean[1], "thumbnail": clean[2]}


def lookup(url: str) -> Dict[str, Any]:
    """Ask the platform for the title and channel. Raises on network errors."""
    if re.search(r"youtube\.com|youtu\.be", url or "", re.I):
        try:
            info = _youtube_oembed(url)
            if info.get("title"):
                return info
        except Exception:
            pass  # private/members-only or oEmbed down: try yt-dlp
    return _ytdlp(url)


def get(stream_id: str) -> Dict[str, Any]:
    """What we know about a stream (may be empty). Never touches the network."""
    with _lock:
        return dict(_load().get(stream_id or "", {}))


def remember(stream_id: str, info: Dict[str, Any]) -> None:
    if not stream_id:
        return
    with _lock:
        cur = _load().get(stream_id, {})
        for k, v in info.items():
            if v not in (None, ""):
                cur[k] = v
        cur["updated_at"] = time.time()
        _load()[stream_id] = cur
        _save()


def _fetch(stream_id: str, url: str) -> None:
    try:
        info = lookup(url)
        ok = bool(info.get("title"))
        info = {k: v for k, v in info.items() if v}
        info["url"] = url
        info["tried_at"] = time.time()
        info["found"] = ok or bool(get(stream_id).get("title"))
        remember(stream_id, info)
        if ok:
            logger.info(f"Stream title for {stream_id}: {info.get('title')!r} ({info.get('channel', '')})")
    except Exception as e:
        logger.debug(f"Stream title lookup failed for {stream_id}: {e}")
        remember(stream_id, {"url": url, "tried_at": time.time()})
    finally:
        with _lock:
            _inflight.discard(stream_id)


def ensure(stream_id: str, url: str = "", wait: bool = False) -> None:
    """Look the stream up in the background unless we already know it or tried recently."""
    url = url or get(stream_id).get("url") or url_for(stream_id)
    if not stream_id or not url:
        return
    known = get(stream_id)
    if known.get("title") or (time.time() - float(known.get("tried_at") or 0)) < RETRY_AFTER:
        return
    with _lock:
        if stream_id in _inflight:
            return
        _inflight.add(stream_id)
    if wait:
        _fetch(stream_id, url)
    else:
        threading.Thread(target=_fetch, args=(stream_id, url), daemon=True, name=f"stream-info-{stream_id}").start()


def describe(stream_id: str, url: str = "") -> Dict[str, str]:
    """Title / channel / url for the Studio, with honest fallbacks when the lookup found nothing."""
    info = get(stream_id)
    url = url or info.get("url") or url_for(stream_id)
    channel = info.get("channel") or channel_from_url(url)
    return {"stream_title": info.get("title") or "", "stream_channel": channel, "stream_url": url,
            "stream_thumbnail": info.get("thumbnail") or ""}
