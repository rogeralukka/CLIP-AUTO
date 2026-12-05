"""CLIP AUTO studio: local web UI backend (FastAPI).

Run:  .\\.venv\\Scripts\\python.exe server.py      then open http://127.0.0.1:8765

Wraps the existing pipeline/queue. Nothing here uploads anything anywhere; it only
serves files on your own machine to your own browser (bound to 127.0.0.1).
"""
import datetime
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

from clipper.bounties import (  # noqa: E402
    delete_bounty, get_bounty, import_bounty_as_campaign,
    link_bounty_account, load_bounties, upsert_bounty,
)
from clipper.campaigns import delete_campaign, list_campaigns, load_campaign, save_campaign  # noqa: E402
from clipper.config import load_config, save_user_override  # noqa: E402
from clipper.judge import ensure_ollama_running, is_ollama_available  # noqa: E402
from clipper.pipeline import rerender_clip  # noqa: E402
from clipper.queue import (  # noqa: E402
    add_job, cancel_job, clear_finished_jobs, confirm_render_moments, delete_job,
    ensure_worker_running, load_jobs, mutate_job, pause_job, resume_job, extract_media_metadata,
)
from clipper.social import (  # noqa: E402
    LOGIN_LINKS, PLATFORM_LINKS, PLATFORMS, list_chrome_profiles, open_in_profile, calculate_next_slot, connect_youtube, connection_state, delete_account,
    delete_schedule_entry, disconnect, get_account, get_daily_scheduled_count, has_client_secret, load_accounts,
    mark_platform, queue_view, retry_platform, save_client_secret, save_credentials, schedule_clip_to_account,
    start_due_loop, upsert_account, connection_info, auto_plan, PLATFORM_DAILY_CAP, YOUTUBE_PROJECT_DAILY,
    TIKTOK_UNAUDITED_USERS,
)
from clipper import social_auth  # noqa: E402

app = FastAPI(title="CLIP AUTO Studio")
MEDIA_DIRS = [os.path.join(ROOT, d) for d in ("clips", "exports", "downloads", "campaigns")]
_rerender_lock = threading.Lock()
logger = logging.getLogger("clipper.server")
# Re-renders queued or running in THIS server process. A "busy" flag saved in a file while the
# server was stopped would otherwise leave that clip stuck as "rendering" forever.
_ACTIVE_RERENDERS: set = set()
_live_sessions: Dict[str, Dict[str, Any]] = {}
_ollama_thread: Optional[threading.Thread] = None


def _start_ollama_in_background():
    """Start Ollama in a background thread if it is not already running."""
    global _ollama_thread
    if _ollama_thread is not None and _ollama_thread.is_alive():
        return
    cfg = load_config()
    endpoint = cfg.get("llm", {}).get("endpoint", "http://localhost:11434")
    _ollama_thread = threading.Thread(target=ensure_ollama_running, args=(endpoint,), daemon=True, name="OllamaStarter")
    _ollama_thread.start()


ACTIVE_SESSIONS_FILE = os.path.join(ROOT, "downloads", "live_buffer", "active_sessions.json")


def _save_active_sessions():
    try:
        os.makedirs(os.path.dirname(ACTIVE_SESSIONS_FILE), exist_ok=True)
        active_list = []
        for sid, s in _live_sessions.items():
            c = s.get("clipper")
            active_list.append({
                "sid": sid,
                "url": s.get("url"),
                "started": s.get("started"),
                "quality": getattr(c, "quality", "data_saver"),
                "preset": getattr(c, "preset_name", "classic_yellow"),
                "campaign_id": getattr(c, "campaign", {}).get("id") if getattr(c, "campaign", None) else None,
                "sensitivity": getattr(c, "sensitivity", 2.0),
            })
        with open(ACTIVE_SESSIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(active_list, f, indent=2)
    except Exception:
        pass


def _restore_active_sessions():
    from clipper.live import LiveStreamClipper
    restored_urls = set()

    # 1. Restore only intentionally active sessions from ACTIVE_SESSIONS_FILE
    if os.path.isfile(ACTIVE_SESSIONS_FILE):
        try:
            with open(ACTIVE_SESSIONS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for item in saved:
                url = item.get("url")
                if not url or url in restored_urls:
                    continue
                camp = _campaign_or_none(item.get("campaign_id"))
                lc = LiveStreamClipper(
                    stream_url=url,
                    quality=item.get("quality"),
                    preset_name=item.get("preset") or "classic_yellow",
                    campaign=camp,
                    sensitivity=float(item.get("sensitivity") or 2.0),
                )
                # Never resurrect sessions marked stopped or completed
                if getattr(lc, "status", "") in ("stopped", "completed"):
                    continue
                t = None
                if not lc.is_paused:
                    t = threading.Thread(target=lc.run_loop, daemon=True, name=f"live-{lc.stream_id}")
                    t.start()
                sid = item.get("sid") or f"{int(time.time())}_{re.sub(r'[^a-zA-Z0-9_]', '', lc.stream_id)[:10]}"
                _live_sessions[sid] = {"url": url, "clipper": lc, "thread": t, "started": item.get("started", time.strftime("%H:%M"))}
                restored_urls.add(url)
        except Exception:
            pass

    # 2. Only inspect state.json if ACTIVE_SESSIONS_FILE is missing/empty (crash recovery)
    # AND strictly ignore any sessions that are stopped, completed, or marked inactive!
    if not restored_urls and (not os.path.isfile(ACTIVE_SESSIONS_FILE) or os.path.getsize(ACTIVE_SESSIONS_FILE) < 5):
        for state_path in glob.glob(os.path.join(ROOT, "downloads", "live_buffer", "*", "state.json")):
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    st_data = json.load(f)
                status = st_data.get("status", "")
                if status in ("stopped", "completed") or st_data.get("is_stopped") or st_data.get("is_active") is False:
                    continue
                url = st_data.get("stream_url")
                if url and url not in restored_urls:
                    lc = LiveStreamClipper(stream_url=url, quality=st_data.get("quality"))
                    if getattr(lc, "status", "") in ("stopped", "completed"):
                        continue
                    t = None
                    if not lc.is_paused:
                        t = threading.Thread(target=lc.run_loop, daemon=True, name=f"live-{lc.stream_id}")
                        t.start()
                    sid = f"saved_{re.sub(r'[^a-zA-Z0-9_]', '', lc.stream_id)[:10]}"
                    _live_sessions[sid] = {"url": url, "clipper": lc, "thread": t, "started": time.strftime("%H:%M")}
                    restored_urls.add(url)
            except Exception:
                pass


@app.on_event("startup")
def _on_startup():
    ensure_worker_running()
    start_due_loop()          # publishes Instagram posts when their time comes (while Studio runs)
    _start_ollama_in_background()
    _restore_active_sessions()


# ----------------------------------------------------------------- helpers
def _job(job_id: str) -> Dict[str, Any]:
    job = load_jobs().get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


_last_gpu_cache = {"time": 0.0, "data": {"ok": False}}


def _gpu_status() -> Dict[str, Any]:
    now = time.time()
    if now - _last_gpu_cache["time"] < 3.0:
        return _last_gpu_cache["data"]
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
        name, used, total, util = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        res = {"ok": True, "name": name, "mem_used": int(used), "mem_total": int(total), "util": int(util)}
    except Exception:
        res = {"ok": False}
    _last_gpu_cache["time"] = now
    _last_gpu_cache["data"] = res
    return res


# ----------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(ROOT, "web", "index.html"), "r", encoding="utf-8") as f:
        html = f.read()
    v = int(time.time())
    html = html.replace('/static/app.js', f'/static/app.js?v={v}')
    html = html.replace('/static/style.css', f'/static/style.css?v={v}')
    return HTMLResponse(content=html, headers={
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0"
    })


app.mount("/static", StaticFiles(directory=os.path.join(ROOT, "web")), name="static")


class MediaFileResponse(FileResponse):
    chunk_size = 512 * 1024  # 512 KB chunks for high-throughput video streaming


@app.get("/media")
async def media(path: str, t: Optional[str] = None):
    """Serve a local clip/audio file to the browser (only from the project's own folders)."""
    full = os.path.abspath(path if os.path.isabs(path) else os.path.join(ROOT, path))
    if not any(full.startswith(d + os.sep) for d in MEDIA_DIRS) or not os.path.isfile(full):
        raise HTTPException(404, "Not found")
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "no-cache, no-store, must-revalidate" if t else "public, max-age=86400",
        "Pragma": "no-cache" if t else "",
        "Expires": "0" if t else "",
    }
    return MediaFileResponse(full, headers=headers)


# ----------------------------------------------------------------- system
@app.get("/api/system")
def system():
    cfg = load_config()
    llm = cfg.get("llm", {})
    endpoint = llm.get("endpoint", "http://localhost:11434")
    ok, models = is_ollama_available(endpoint)
    if not ok:
        _start_ollama_in_background()
    presets = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob("presets/*.json"))
    from clipper.llm_cascade import get_llm_status
    cascade_status = get_llm_status()
    return {
        "gpu": _gpu_status(),
        "ollama": {"running": ok, "models": models},
        "llm": {"enabled": bool(llm.get("enabled")), "model": llm.get("model")},
        "cascade": cascade_status,
        "whisper_model": cfg.get("audio", {}).get("whisper_model", "large-v3"),
        "presets": presets,
        "polish": {"progress_bar": cfg.get("polish", {}).get("progress_bar", True)},
        "gameplay_aspect": cfg.get("facecam", {}).get("gameplay_aspect", "16:9"),
        "default_sensitivity": cfg.get("signals", {}).get("default_sensitivity", "Medium"),
        "live_sensitivity": cfg.get("signals", {}).get("live_sensitivity", 2.2),
    }


class SettingsIn(BaseModel):
    llm_enabled: Optional[bool] = None
    llm_model: Optional[str] = None
    whisper_model: Optional[str] = None
    progress_bar: Optional[bool] = None
    gameplay_aspect: Optional[str] = None
    default_sensitivity: Optional[str] = None
    live_sensitivity: Optional[float] = None


@app.post("/api/settings")
def settings(s: SettingsIn):
    if s.llm_enabled is not None or s.llm_model:
        vals = {}
        if s.llm_enabled is not None:
            vals["enabled"] = s.llm_enabled
        if s.llm_model:
            vals["model"] = s.llm_model
        save_user_override("llm", vals)
    if s.whisper_model:
        save_user_override("audio", {"whisper_model": s.whisper_model})
    if s.progress_bar is not None:
        save_user_override("polish", {"progress_bar": s.progress_bar})
    if s.gameplay_aspect:
        save_user_override("facecam", {"gameplay_aspect": s.gameplay_aspect})
    if s.default_sensitivity:
        save_user_override("signals", {"default_sensitivity": s.default_sensitivity})
    if s.live_sensitivity is not None:
        save_user_override("signals", {"live_sensitivity": float(s.live_sensitivity)})
        for v in _live_sessions.values():
            c = v.get("clipper")
            if c and hasattr(c, "update_sensitivity"):
                c.update_sensitivity(float(s.live_sensitivity))
    return system()


# ----------------------------------------------------------------- jobs
class NewJobs(BaseModel):
    links: List[str]
    campaign_id: Optional[str] = None
    quality: str = "1080p"
    top: Optional[int] = None
    sensitivity: float = 2.0
    review: bool = False
    preset: Optional[str] = None
    cpu: bool = False
    layout: str = "auto"


@app.get("/api/jobs")
def jobs():
    js = list(load_jobs().values())
    js.sort(key=lambda j: j.get("created_at") or "", reverse=True)
    try:
        assigned_map = {}
        for p in queue_view():
            cp = p.get("clip_path")
            if p.get("status") == "FAILED":
                continue
            if cp:
                norm = os.path.normpath(os.path.abspath(cp)).lower()
                assigned_map[norm] = p.get("account_name") or p.get("account_id")
        for j in js:
            if not j.get("title") or not j.get("thumbnail"):
                m = extract_media_metadata(j.get("vod_input", ""))
                if not j.get("title"):
                    j["title"] = m.get("title") or j.get("vod_input", "")
                if not j.get("thumbnail"):
                    j["thumbnail"] = m.get("thumbnail") or ""
            for c in j.get("clips", []):
                p = c.get("path")
                if p:
                    norm_p = os.path.normpath(os.path.abspath(p)).lower()
                    c["assigned_account"] = assigned_map.get(norm_p)
                if c.get("busy") and f"job:{j.get('id')}:{j.get('clips', []).index(c)}" not in _ACTIVE_RERENDERS:
                    c["busy"] = False
                _enrich_clip_crop(c, j)
    except Exception:
        pass
    return [j for j in js if not j.get("is_dev_test")]


@app.post("/api/jobs")
def create_jobs(body: NewJobs):
    ids = []
    for raw in body.links:
        link = raw.strip()
        if not link:
            continue
        ids.append(add_job(
            vod_input=link,
            campaign_id=body.campaign_id or None,
            quality=body.quality,
            mode="MANUAL" if body.top else "AUTO",
            top=body.top,
            z_thresh=body.sensitivity,
            preset=body.preset or None,
            use_cpu=body.cpu,
            auto_render=not body.review,
            layout=body.layout if body.layout in ("auto", "split", "duo", "gameplay", "face", "irl") else "auto",
        ))
    if not ids:
        raise HTTPException(400, "Paste at least one link")
    return {"ids": ids}


@app.post("/api/jobs/{job_id}/do/{action}")
def job_action(job_id: str, action: str):
    _job(job_id)
    if action == "pause":
        pause_job(job_id)
    elif action == "resume":
        resume_job(job_id)
    elif action == "cancel":
        cancel_job(job_id)
    else:
        raise HTTPException(400, "Unknown action")
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def remove_job(job_id: str):
    delete_job(job_id)
    return {"ok": True}


@app.post("/api/jobs-clear-finished")
def clear_finished():
    clear_finished_jobs()
    return {"ok": True}


@app.get("/api/jobs/{job_id}/curve")
def curve(job_id: str):
    job = _job(job_id)
    moms = job.get("detected_moments") or []
    vod_id = (moms[0].get("vod_id") if moms else None)
    path = os.path.join("downloads", vod_id or "", "hype_curve.json")
    if not vod_id or not os.path.isfile(path):
        return {"composite": [], "signals": {}, "step": 5}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Confirm(BaseModel):
    selected: List[int]
    moments: List[Dict[str, Any]]


@app.post("/api/jobs/{job_id}/confirm")
def confirm(job_id: str, body: Confirm):
    _job(job_id)
    confirm_render_moments(job_id, body.selected, updated_moments=body.moments or None)
    return {"ok": True}


# ----------------------------------------------------------------- clips
class ClipStatus(BaseModel):
    status: str  # KEPT | REJECTED | PENDING


@app.post("/api/jobs/{job_id}/clips/{idx}/status")
def clip_status(job_id: str, idx: int, body: ClipStatus):
    def _set(j):
        j["clips"][idx]["status"] = body.status
    mutate_job(job_id, _set)
    return {"ok": True}


class Rerender(BaseModel):
    layout: Optional[str] = None
    hook_title: Optional[str] = None
    hook_x: Optional[int] = None
    hook_y: Optional[int] = None
    hook_font_size: Optional[int] = None
    preset: Optional[str] = None
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    captions_enabled: Optional[bool] = True
    caption_glow: Optional[bool] = True
    caption_x: Optional[int] = None
    caption_y: Optional[int] = None
    font_size: Optional[int] = None
    custom_cam: Optional[List[int]] = None
    custom_game: Optional[List[int]] = None
    title: Optional[str] = None
    description: Optional[str] = None
    hashtags: Optional[str] = None


class RewriteRequest(BaseModel):
    transcript: str = ""
    hook_title: str = ""
    streamer: Optional[str] = None
    campaign_id: Optional[str] = None


def _do_rerender(job_id: str, idx: int, body: Rerender):
    with _rerender_lock:
        job = load_jobs().get(job_id, {})
        clip = job["clips"][idx]
        campaign = job.get("campaign") or None
        try:
            def on_progress(f: float):
                pct = round(max(0.0, min(100.0, f * 100)), 1)
                def _prog(j):
                    if idx < len(j.get("clips", [])):
                        j["clips"][idx]["progress"] = pct
                        j["clips"][idx]["status_text"] = f"Rendering 9:16 vertical on NVENC GPU ({pct:.0f}%)"
                mutate_job(job_id, _prog)

            extra_crop = {}
            if "custom_cam" in getattr(body, "model_fields_set", getattr(body, "__fields_set__", set())):
                extra_crop["custom_cam"] = body.custom_cam
            if "custom_game" in getattr(body, "model_fields_set", getattr(body, "__fields_set__", set())):
                extra_crop["custom_game"] = body.custom_game

            new_clip = rerender_clip(
                clip,
                layout=body.layout,
                hook_title=body.hook_title,
                hook_x=body.hook_x,
                hook_y=body.hook_y,
                hook_font_size=body.hook_font_size,
                preset_name=body.preset or job.get("preset"),
                campaign=campaign,
                overlay=(campaign or {}).get("overlay"),
                cpu=job.get("use_cpu", False),
                start_seconds=body.start_seconds,
                end_seconds=body.end_seconds,
                captions_enabled=body.captions_enabled if body.captions_enabled is not None else True,
                caption_glow=body.caption_glow if body.caption_glow is not None else True,
                caption_x=body.caption_x,
                caption_y=body.caption_y,
                font_size=body.font_size,
                source_video=job.get("video_path"),
                vod_input=job.get("vod_input"),
                progress_cb=on_progress,
                **extra_crop
            )
            if body.title or body.description or body.hashtags:
                new_clip.setdefault("platforms", {})
                if body.title:
                    new_clip["platforms"]["youtube_title"] = body.title
                    new_clip["suggested_title"] = body.title
                if body.description:
                    new_clip["platforms"]["youtube_description"] = body.description
                    new_clip["suggested_description"] = body.description
                if body.hashtags:
                    new_clip["platforms"]["hashtags"] = body.hashtags
                    new_clip["suggested_hashtags"] = body.hashtags
            new_clip["status"] = clip.get("status", "PENDING")
            new_clip["rendered_at"] = time.time()
            new_clip["progress"] = 100.0
            new_clip["status_text"] = "Render complete"
            new_clip.pop("busy", None)
        except Exception as e:
            logger.error(f"Rerender failed: {e}", exc_info=True)
            new_clip = dict(clip, busy=False, error=str(e))

        def _set(j):
            j["clips"][idx] = new_clip
        try:
            mutate_job(job_id, _set)
        finally:
            _ACTIVE_RERENDERS.discard(f"job:{job_id}:{idx}")


@app.post("/api/jobs/{job_id}/clips/{idx}/rerender")
def clip_rerender(job_id: str, idx: int, body: Rerender, bg: BackgroundTasks):
    job = _job(job_id)
    if idx >= len(job.get("clips", [])):
        raise HTTPException(404, "Clip not found")

    def _busy(j):
        j["clips"][idx]["busy"] = True
        j["clips"][idx]["progress"] = 0.0
        j["clips"][idx]["status_text"] = "Initializing NVENC GPU render..."
        j["clips"][idx].pop("error", None)
    mutate_job(job_id, _busy)
    _ACTIVE_RERENDERS.add(f"job:{job_id}:{idx}")
    bg.add_task(_do_rerender, job_id, idx, body)
    return {"ok": True}


@app.post("/api/live/clips/{filename}/rerender")
def live_clip_rerender(filename: str, body: Rerender, bg: BackgroundTasks):
    clean_fn = os.path.basename(filename)
    base = os.path.splitext(clean_fn)[0]
    matched = glob.glob(os.path.join(ROOT, "clips", "live", "*", f"{base}_metadata.json"))
    if not matched:
        matched = glob.glob(os.path.join(ROOT, "clips", "live", "*", f"{clean_fn}"))
    if not matched:
        raise HTTPException(404, "Live clip not found")

    meta_file = matched[0]
    if not meta_file.endswith(".json"):
        meta_file = os.path.splitext(meta_file)[0] + "_metadata.json"

    with open(meta_file, "r", encoding="utf-8") as f:
        c_data = json.load(f)

    # Immediately mark busy in meta file and live cache so polling in frontend waits
    c_data["busy"] = True
    c_data["progress"] = 0.0
    c_data["status_text"] = "Initializing NVENC GPU render..."
    c_data.pop("error", None)
    with open(meta_file, "w", encoding="utf-8") as fp:
        json.dump(c_data, fp, indent=2, default=str)

    with _live_clips_cache_lock:
        global _live_clips_cache, _live_clips_cache_time
        for c in _live_clips_cache:
            if c.get("filename") == clean_fn or os.path.basename(c.get("path", "")) == clean_fn:
                c["busy"] = True
                c["progress"] = 0.0
                c["status_text"] = "Initializing NVENC GPU render..."
                c.pop("error", None)
                break
        _live_clips_cache_time = 0.0

    def _do_live_rerender():
        with _rerender_lock:
            try:
                def on_progress(p: float):
                    pct = round(max(0.0, min(100.0, p * 100)), 1)
                    with _live_clips_cache_lock:
                        global _live_clips_cache, _live_clips_cache_time
                        for c in _live_clips_cache:
                            if c.get("filename") == clean_fn or os.path.basename(c.get("path", "")) == clean_fn:
                                c["busy"] = True
                                c["progress"] = pct
                                c["status_text"] = f"Rendering 9:16 vertical on NVENC GPU ({pct:.0f}%)"
                                break
                        _live_clips_cache_time = time.time()

                extra_crop = {}
                if "custom_cam" in getattr(body, "model_fields_set", getattr(body, "__fields_set__", set())):
                    extra_crop["custom_cam"] = body.custom_cam
                if "custom_game" in getattr(body, "model_fields_set", getattr(body, "__fields_set__", set())):
                    extra_crop["custom_game"] = body.custom_game

                new_clip = rerender_clip(
                    c_data,
                    layout=body.layout,
                    hook_title=body.hook_title,
                    hook_x=body.hook_x,
                    hook_y=body.hook_y,
                    hook_font_size=body.hook_font_size,
                    preset_name=body.preset,
                    campaign=None,
                    cpu=False,
                    start_seconds=body.start_seconds,
                    end_seconds=body.end_seconds,
                    captions_enabled=body.captions_enabled if body.captions_enabled is not None else True,
                    caption_glow=body.caption_glow if body.caption_glow is not None else True,
                    caption_x=body.caption_x,
                    caption_y=body.caption_y,
                    font_size=body.font_size,
                    progress_cb=on_progress,
                    **extra_crop
                )
                if body.title or body.description or body.hashtags:
                    new_clip.setdefault("platforms", {})
                    if body.title:
                        new_clip["platforms"]["youtube_title"] = body.title
                        new_clip["suggested_title"] = body.title
                    if body.description:
                        new_clip["platforms"]["youtube_description"] = body.description
                        new_clip["suggested_description"] = body.description
                    if body.hashtags:
                        new_clip["platforms"]["hashtags"] = body.hashtags
                        new_clip["suggested_hashtags"] = body.hashtags
                new_clip["busy"] = False
                new_clip["progress"] = 100.0
                new_clip["status_text"] = "Render complete"
                new_clip["rendered_at"] = time.time()
                with open(meta_file, "w", encoding="utf-8") as fp:
                    json.dump(new_clip, fp, indent=2, default=str)
                with _live_clips_cache_lock:
                    for i, c in enumerate(_live_clips_cache):
                        if c.get("filename") == clean_fn or os.path.basename(c.get("path", "")) == clean_fn:
                            _live_clips_cache[i] = new_clip
                            break
                    _live_clips_cache_time = 0.0
            except Exception as e:
                logger.error(f"Live clip rerender failed: {e}", exc_info=True)
                c_data["busy"] = False
                c_data["error"] = str(e)
                try:
                    with open(meta_file, "w", encoding="utf-8") as fp:
                        json.dump(c_data, fp, indent=2, default=str)
                except Exception:
                    pass
                with _live_clips_cache_lock:
                    for c in _live_clips_cache:
                        if c.get("filename") == clean_fn:
                            c["busy"] = False
                            c["error"] = str(e)
                            break
                    _live_clips_cache_time = 0.0
            finally:
                _ACTIVE_RERENDERS.discard(f"live:{clean_fn}")

    _ACTIVE_RERENDERS.add(f"live:{clean_fn}")
    bg.add_task(_do_live_rerender)
    return {"ok": True}


# ----------------------------------------------------------------- editor: filmstrip & range preview
EDITOR_CACHE = os.path.join(ROOT, "downloads", "editor_cache")


class EditorRef(BaseModel):
    job_id: Optional[str] = None
    idx: Optional[int] = None
    live: Optional[str] = None          # live clip filename
    start: float = 0.0
    end: float = 0.0
    n: int = 16


def _editor_clip(ref: EditorRef):
    """(clip, job) for a job clip or a live clip."""
    if ref.live:
        base = os.path.splitext(os.path.basename(ref.live))[0]
        found = glob.glob(os.path.join(ROOT, "clips", "live", "*", f"{base}_metadata.json"))
        if not found:
            raise HTTPException(404, "Live clip not found")
        with open(found[0], "r", encoding="utf-8") as f:
            return json.load(f), None
    job = _job(ref.job_id or "")
    clips = job.get("clips", [])
    if ref.idx is None or not (0 <= ref.idx < len(clips)):
        raise HTTPException(404, "Clip not found")
    return clips[ref.idx], job


def _full_video_source(clip: Dict[str, Any], job: Optional[Dict[str, Any]],
                       why: Optional[List[str]] = None) -> Optional[str]:
    """A local video covering the whole stream/video (not just the clip), if we have one."""
    from clipper.pipeline import _is_video_file, _live_buffer_for_clip
    if clip.get("buffer_file") or (clip.get("filename") or "").startswith("live_"):
        return _live_buffer_for_clip(clip, 0, why)
    for cand in ((job or {}).get("video_path"), clip.get("source_video"), (job or {}).get("vod_input")):
        if cand and not re.match(r"^https?://", str(cand)):
            if _is_video_file(cand):
                return os.path.abspath(cand)
            alt = os.path.splitext(str(cand))[0] + ".mp4"
            if _is_video_file(alt):
                return os.path.abspath(alt)
    return None


def _grab_frame(src: str, t: float, out: str) -> bool:
    if os.path.isfile(out) and os.path.getsize(out) > 0:
        return True
    from clipper.utils import get_ffmpeg_path
    ff = get_ffmpeg_path() or "ffmpeg"
    tail = ["-ss", f"{max(0.0, t):.2f}", "-i", src, "-frames:v", "1", "-vf", "scale=192:-2", "-q:v", "6", out]
    # A thumbnail only needs the nearest keyframe: decoding keyframes only is ~4x faster.
    # If that gives nothing (no keyframe left before the end), decode normally.
    for extra in (["-skip_frame", "nokey"], []):
        try:
            subprocess.run([ff, "-loglevel", "error", "-y"] + extra + tail, capture_output=True, timeout=30)
        except Exception:
            continue
        if os.path.isfile(out) and os.path.getsize(out) > 0:
            return True
    return False


@app.post("/api/editor/filmstrip")
def editor_filmstrip(ref: EditorRef):
    """Real frames across [start, end] of the stream for the editor timeline.

    Uses the full source when it is on disk (live recording, local file); otherwise only the
    clip's own rough cut exists, so frames outside it come back as null."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    clip, job = _editor_clip(ref)
    # n == 0: only say what is available (fast), no frames
    n = 0 if ref.n == 0 else max(4, min(32, int(ref.n or 16)))
    t0, t1 = float(ref.start), max(float(ref.start) + 1.0, float(ref.end))
    why: List[str] = []
    full = _full_video_source(clip, job, why)
    rough = clip.get("rough_path")
    c_start = float(clip.get("start_seconds", 0.0))
    c_end = float(clip.get("end_seconds", c_start))
    key = hashlib.md5(f"{full or rough}|{os.path.getmtime(full or rough) if (full or rough) and os.path.isfile(full or rough) else 0}".encode()).hexdigest()[:16]
    d = os.path.join(EDITOR_CACHE, key)
    os.makedirs(d, exist_ok=True)
    times = [t0 + (i + 0.5) * (t1 - t0) / n for i in range(n)] if n else []

    def one(t):
        if full:
            src, at = full, t
        elif rough and os.path.isfile(rough) and c_start <= t <= c_end:
            src, at = rough, t - c_start
        else:
            return None
        out = os.path.join(d, f"f_{int(round(t * 10))}.jpg")
        return out if _grab_frame(src, at, out) else None

    with ThreadPoolExecutor(max_workers=max(2, min(8, (os.cpu_count() or 4)))) as ex:
        paths = list(ex.map(one, times))
    from clipper.downloader import is_url
    is_live = bool(clip.get("buffer_file") or (clip.get("filename") or "").startswith("live_"))
    vod = (job or {}).get("vod_input") or clip.get("vod_input")
    # can the clip be made longer? Needs the whole recording here, or a link to download from
    can_extend = bool(full) or (not is_live and bool(vod) and is_url(vod))
    return {"source": "full" if full else ("clip_only" if rough else "none"),
            "can_extend": can_extend,
            "reason": (why[0] if why else ("only the clip was kept" if not full else "")),
            "clip_start": c_start, "clip_end": c_end,
            "times": [round(t, 2) for t in times],
            "frames": [os.path.relpath(p, ROOT).replace(os.sep, "/") if p else None for p in paths]}


@app.post("/api/editor/preview")
def editor_preview(ref: EditorRef):
    """A playable copy of [start, end] (same size as the clip's source) so the editor can show
    footage you are extending into BEFORE you press Re-Make."""
    import hashlib
    clip, job = _editor_clip(ref)
    start, end = float(ref.start), float(ref.end)
    if end - start < 1.0 or end - start > 900:
        raise HTTPException(400, "Range must be between 1 s and 15 min")
    from clipper.cutter import cut_rough_clip
    from clipper.downloader import download_video_section, is_url, video_height
    full = _full_video_source(clip, job)
    os.makedirs(EDITOR_CACHE, exist_ok=True)
    tag = hashlib.md5(f"{full or clip.get('path')}|{start:.2f}|{end:.2f}".encode()).hexdigest()[:16]
    out = os.path.join(EDITOR_CACHE, f"preview_{tag}.mp4")
    if not (os.path.isfile(out) and os.path.getsize(out) > 1024):
        try:
            if full:
                cut_rough_clip(full, start, end, out, use_cpu=bool((job or {}).get("use_cpu", False)))
            else:
                src = (job or {}).get("vod_input") or clip.get("vod_input")
                if not (src and is_url(src)):
                    raise HTTPException(409, "The original video isn't on this PC, so new footage can't be previewed.")
                sec, off = download_video_section(src, start_sec=start, end_sec=end,
                                                  quality=clip.get("quality", "1080p"), output_dir="downloads")
                cut_rough_clip(sec, off, off + (end - start), out, use_cpu=bool((job or {}).get("use_cpu", False)))
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Editor preview failed: {e}", exc_info=True)
            raise HTTPException(500, f"Preview failed: {e}")
    rough = clip.get("rough_path")
    if rough and os.path.isfile(rough) and video_height(out) and video_height(rough) and video_height(out) != video_height(rough):
        # crop boxes are in the rough clip's pixels; a different size would put them in the wrong place
        logger.warning(f"Preview is {video_height(out)}p but the clip source is {video_height(rough)}p")
    return {"path": os.path.relpath(out, ROOT).replace(os.sep, "/"), "start": start, "end": end}


@app.post("/api/clips/ai-rewrite")
def ai_rewrite(req: RewriteRequest):
    """Generate viral platform title, description, and hashtags using LLM cascade or fallback."""
    from clipper.llm_cascade import call_llm_cascade
    prompt = f"""You are an elite short-form video viral editor (YouTube Shorts, TikTok, Reels).
Generate high-converting post metadata for this clip:
Transcript: "{req.transcript[:600]}"
Hook: "{req.hook_title}"

Output ONLY valid JSON with keys:
"title": punchy engaging title under 55 characters, no quotes
"description": 1-2 sentence compelling curiosity-driven description
"hashtags": 4-6 viral hashtags starting with # separated by spaces (e.g. #shorts #gaming #viral)
"""
    raw = call_llm_cascade(prompt, preferred_model="groq")
    if raw:
        try:
            import json, re
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                d = json.loads(m.group(0))
                return {
                    "title": d.get("title", req.hook_title or "Viral Moment"),
                    "description": d.get("description", ""),
                    "hashtags": d.get("hashtags", "#shorts #gaming #viral")
                }
        except Exception:
            pass
    from clipper.qc import generate_platform_metadata
    m = generate_platform_metadata(hook_title=req.hook_title, transcript=req.transcript)
    return {
        "title": (m.get("youtube_title", "") or req.hook_title or "Viral Moment").replace(" #Shorts", ""),
        "description": m.get("youtube_description", ""),
        "hashtags": m.get("hashtags", "#shorts #gaming #viral")
    }


@app.post("/api/jobs/{job_id}/export")
def export_kept(job_id: str):
    job = _job(job_id)
    camp = (job.get("campaign") or {}).get("id") or "general"
    out_dir = os.path.join(ROOT, "exports", camp, time.strftime("%Y-%m-%d"))
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for c in job.get("clips", []):
        if c.get("status") != "KEPT" or not os.path.isfile(c.get("path", "")):
            continue
        base = f"{job_id}_{os.path.splitext(os.path.basename(c['path']))[0]}"
        shutil.copy2(c["path"], os.path.join(out_dir, base + ".mp4"))
        p = c.get("platforms") or {}
        with open(os.path.join(out_dir, base + "_captions.txt"), "w", encoding="utf-8") as f:
            f.write(f"HOOK: {c.get('hook_title') or ''}\n\n")
            for k, v in p.items():
                f.write(f"--- {k} ---\n{v}\n\n")
        n += 1
    return {"exported": n, "folder": out_dir}


@app.post("/api/open-folder")
def open_folder(body: Dict[str, str]):
    """Open a folder in Windows Explorer (local convenience)."""
    path = os.path.abspath(body.get("path", ""))
    if os.path.isdir(path) and path.startswith(ROOT) and hasattr(os, "startfile"):
        os.startfile(path)  # type: ignore[attr-defined]
    return {"ok": True}


# ----------------------------------------------------------------- campaigns
@app.get("/api/campaigns")
def campaigns():
    return list_campaigns()


@app.post("/api/campaigns")
def upsert_campaign(body: Dict[str, Any]):
    cid = body.pop("id", None) or None
    return {"id": save_campaign(body, cid)}


@app.delete("/api/campaigns/{cid}")
def remove_campaign(cid: str):
    return {"ok": delete_campaign(cid)}


# ----------------------------------------------------------------- live
class LiveIn(BaseModel):
    url: str
    campaign_id: Optional[str] = None
    preset: Optional[str] = None
    sensitivity: Optional[float] = 2.2
    quality: Optional[str] = "data_saver"


_live_clips_cache: List[Dict[str, Any]] = []
_live_clips_cache_time: float = 0.0
_live_clips_cache_lock = threading.Lock()


def _get_clip_creation_time(meta_path: str, meta_data: Optional[Dict[str, Any]] = None) -> float:
    """Return an immutable timestamp for a clip so rating/editing it never changes its display order."""
    if meta_data and meta_data.get("created_at"):
        try:
            return float(meta_data["created_at"])
        except (ValueError, TypeError):
            pass

    if meta_data is None and os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                d = json.load(f)
            if d.get("created_at"):
                return float(d["created_at"])
        except Exception:
            pass

    # Check the mp4 file's modification time (mp4 is never written to on rating/feedback)
    mp4_path = meta_path.replace("_metadata.json", ".mp4")
    if os.path.isfile(mp4_path):
        try:
            return os.path.getmtime(mp4_path)
        except Exception:
            pass

    # Extract date from folder (e.g. 2026-11-19) and time from filename (e.g. 132758)
    try:
        parts = os.path.normpath(meta_path).split(os.sep)
        date_str = parts[-2] if len(parts) >= 2 else ""
        fn = parts[-1]
        m = re.search(r"(\d{2})(\d{2})(\d{2})", fn)
        if m and re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
            time_str = f"{date_str} {m.group(1)}:{m.group(2)}:{m.group(3)}"
            dt = datetime.datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
            return dt.timestamp()
    except Exception:
        pass

    try:
        return os.path.getctime(meta_path)
    except Exception:
        return os.path.getmtime(meta_path)


_FRAME_SIZE_CACHE: Dict[str, Any] = {}


def _probe_frame_size(src: Optional[str]):
    """Real picture size of a clip's source (cached: /api/jobs is polled every few seconds)."""
    if not src or not os.path.isfile(src):
        return None
    key = f"{src}|{os.path.getmtime(src)}"
    if key not in _FRAME_SIZE_CACHE:
        size = None
        try:
            import cv2
            cap = cv2.VideoCapture(src)
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()
            size = (w, h) if w > 0 and h > 0 else None
        except Exception:
            size = None
        _FRAME_SIZE_CACHE[key] = size
    return _FRAME_SIZE_CACHE[key]


_DURATION_CACHE: Dict[str, float] = {}


def _media_duration_cached(path: Optional[str]) -> Optional[float]:
    """Length of a media file in seconds, cached per (file, size bucket) so polling stays cheap.
    Growing live buffers are re-measured at most every ~16 MB of new data."""
    if not path or not os.path.isfile(path):
        return None
    key = f"{path}|{os.path.getsize(path) // (16 * 1024 * 1024)}"
    if key not in _DURATION_CACHE:
        try:
            from clipper.detection import get_media_duration_seconds
            _DURATION_CACHE[key] = float(get_media_duration_seconds(path))
        except Exception:
            _DURATION_CACHE[key] = 0.0
    return _DURATION_CACHE[key] or None


def _clip_source_duration(c: Dict[str, Any], job: Optional[Dict[str, Any]] = None) -> Optional[float]:
    """How far the editor may extend this clip: the end of what was actually captured/downloaded."""
    if c.get("buffer_file"):
        return _media_duration_cached(c["buffer_file"])
    if (c.get("filename") or "").startswith("live_"):
        try:
            from clipper.pipeline import _live_buffer_for_clip
            buf = _live_buffer_for_clip(c, 0)
            return _media_duration_cached(buf) if buf else None
        except Exception:
            return None
    for cand in ((job or {}).get("video_path"), c.get("audio_path")):
        d = _media_duration_cached(cand)
        if d:
            return d
    return None


def _enrich_clip_crop(c: Dict[str, Any], job: Optional[Dict[str, Any]] = None) -> None:
    """Ensure clip has exact frame_size, default crop_game, and default crop_cam matching ffmpeg."""
    try:
        c["source_duration"] = _clip_source_duration(c, job)
    except Exception:
        c["source_duration"] = None
    try:
        fcam = c.get("facecam") or {}
        frame_size = fcam.get("frame_size") or _probe_frame_size(c.get("rough_path") or c.get("path")) or (1920, 1080)
        src_w, src_h = int(frame_size[0]), int(frame_size[1])
        c["frame_w"] = src_w
        c["frame_h"] = src_h
        # Heights of the title band and the cam section in the 1080x1920 output, exactly as
        # the renderer plans them, so the editor's live preview matches the real render.
        try:
            from clipper.cutter import plan_cam_band, _cam_max_scale, TOP_BAND
            info = dict(fcam)
            info.setdefault("frame_size", (src_w, src_h))
            if c.get("custom_cam"):
                info["custom_cam"] = c["custom_cam"]
            c["top_band"] = TOP_BAND
            c["cam_band_h"] = plan_cam_band("split", info, _cam_max_scale())
        except Exception:
            pass

        # 1. Facecam box
        if c.get("custom_cam"):
            c["crop_cam"] = c["custom_cam"]
        elif fcam.get("cams") and fcam["cams"][0].get("rect"):
            c["crop_cam"] = list(fcam["cams"][0]["rect"])
        elif fcam.get("padded_box"):
            c["crop_cam"] = list(fcam["padded_box"])
        elif fcam.get("face_box"):
            fb = fcam["face_box"]
            c["crop_cam"] = [max(0, fb[0] - 40), max(0, fb[1] - 40), fb[2] + 80, fb[3] + 80]
        else:
            c["crop_cam"] = [int(src_w * 0.04), int(src_h * 0.05), int(src_w * 0.25), int(src_h * 0.25)]

        # 2. Gameplay crop
        if c.get("custom_game"):
            c["crop_game"] = c["custom_game"]
        else:
            from clipper.cutter import plan_cam_band, _cam_max_scale, TOP_BAND
            from clipper.facecam import gameplay_crop_avoiding, cam_region
            cams = list(fcam.get("cams") or [])
            cam = cams[0] if cams else None
            rect = tuple(int(v) for v in c["custom_cam"]) if c.get("custom_cam") else cam_region(fcam, cam, src_w, src_h)
            TOP = TOP_BAND  # must match the renderer, or the box shown != what gets rendered
            cam_max_scale = _cam_max_scale()
            info2 = dict(fcam)
            info2.setdefault("frame_size", (src_w, src_h))
            if c.get("custom_cam"):
                info2["custom_cam"] = c["custom_cam"]
            cam_h = plan_cam_band("split", info2, cam_max_scale)
            game_h = 1920 - TOP - cam_h
            aspect = 1080.0 / max(1, game_h)
            gx, gy, gw, gh = gameplay_crop_avoiding(src_w, src_h, [rect], aspect)
            c["crop_game"] = [gx, gy, gw, gh]
    except Exception:
        try:
            sw = c.get("frame_w") or 1280
            sh = c.get("frame_h") or 720
            gw = int(sh * 0.7606)
            gx = (sw - gw) // 2
            c["crop_game"] = [gx, 0, gw, sh]
            c["crop_cam"] = [int(sw * 0.04), int(sh * 0.05), int(sw * 0.25), int(sh * 0.25)]
        except Exception:
            pass


def _campaign_or_none(cid: Optional[str]) -> Optional[Dict[str, Any]]:
    """A campaign by id, or None when it was deleted (old runs may still point at one)."""
    if not cid or cid == "none":
        return None
    try:
        return load_campaign(cid)
    except Exception:
        logger.warning(f"Campaign {cid} no longer exists; continuing without it")
        return None


def _session_title(v: Dict[str, Any]) -> str:
    try:
        from clipper import stream_info
        c = v.get("clipper")
        sid = getattr(c, "stream_id", "") if c else ""
        return stream_info.describe(sid, v.get("url") or "").get("stream_title", "") if sid else ""
    except Exception:
        return ""


def _live_stream_id(c_data: Dict[str, Any], meta_path: str = "") -> str:
    """Which stream a live clip came from. Newer clips save it; older ones still have the
    recording path (downloads/live_buffer/<stream id>/live_stream.ts)."""
    sid = (c_data.get("stream_id") or "").strip()
    if not sid and c_data.get("buffer_file"):
        sid = os.path.basename(os.path.dirname(str(c_data["buffer_file"]).replace("\\", "/")))
    if not sid and meta_path:
        folder = os.path.basename(os.path.dirname(meta_path))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", folder):  # dated folders hold many streams
            sid = folder
    return sid


def _attach_stream_info(c_data: Dict[str, Any], meta_path: str = "") -> None:
    """Give a live clip its stream title and channel (looked up once per stream, in the background)."""
    from clipper import stream_info
    sid = _live_stream_id(c_data, meta_path)
    if not sid:
        return
    c_data["stream_id"] = sid
    url = c_data.get("stream_url") or ""
    try:
        stream_info.ensure(sid, url)
        si = stream_info.describe(sid, url)
    except Exception:
        return
    if si.get("stream_title") and not c_data.get("stream_title"):
        c_data["stream_title"] = si["stream_title"]
    if si.get("stream_url") and not c_data.get("stream_url"):
        c_data["stream_url"] = si["stream_url"]
    if si.get("stream_channel"):
        c_data["stream_channel"] = c_data.get("streamer") or si["stream_channel"]
        c_data["streamer_name"] = c_data["stream_channel"]


@app.get("/api/live")
def live_status():
    sessions = []
    for k, v in _live_sessions.items():
        is_thread_alive = v["thread"].is_alive() if v.get("thread") else False
        is_paused = getattr(v.get("clipper"), "is_paused", False)
        sess_info = {
            "id": k,
            "url": v["url"],
            "title": _session_title(v),
            "started": v["started"],
            "running": is_thread_alive or not is_paused,
        }
        clipper_inst = v.get("clipper")
        if clipper_inst and hasattr(clipper_inst, "get_telemetry"):
            try:
                sess_info["telemetry"] = clipper_inst.get_telemetry()
            except Exception as e:
                sess_info["telemetry"] = {"status": "error", "activity": str(e), "recent_events": []}
        sessions.append(sess_info)

    global _live_clips_cache, _live_clips_cache_time
    now = time.time()
    with _live_clips_cache_lock:
        busy_map = {
            (c.get("filename") or os.path.basename(c.get("path", ""))): (
                c.get("busy"), c.get("progress"), c.get("status_text")
            )
            for c in (_live_clips_cache or [])
            if c.get("busy")
        }
        if now - _live_clips_cache_time < 3.0 and _live_clips_cache:
            clips = _live_clips_cache
        else:
            meta_files = glob.glob(os.path.join(ROOT, "clips", "live", "*", "*_metadata.json"))
            meta_files.sort(key=_get_clip_creation_time, reverse=True)
            loaded_clips = []
            for meta in meta_files:
                try:
                    with open(meta, "r", encoding="utf-8") as f:
                        c_data = json.load(f)
                        fn = c_data.get("filename") or os.path.basename(meta)
                        if c_data.get("busy") and f"live:{fn}" not in _ACTIVE_RERENDERS:
                            c_data["busy"] = False  # left over from a render the server never finished
                        if fn in busy_map:
                            b_busy, b_prog, b_stat = busy_map[fn]
                            c_data["busy"] = b_busy
                            if b_prog is not None:
                                c_data["progress"] = b_prog
                            if b_stat:
                                c_data["status_text"] = b_stat
                        c_time = float(c_data.get("created_at") or _get_clip_creation_time(meta, c_data))
                        c_data["created_at"] = c_time
                        dt = datetime.datetime.fromtimestamp(c_time)
                        c_data["formatted_time"] = dt.strftime("%b %d · %I:%M %p")

                        # Which site the stream is on (the channel name comes from the stream lookup)
                        sid_guess = (c_data.get("stream_id") or "") + " " + (c_data.get("stream_url") or "") + " " + fn
                        low = sid_guess.lower()
                        if "twitch" in low:
                            c_data["streamer_platform"] = "twitch"
                            m_tw = re.search(r"twitch\.tv/([A-Za-z0-9_]+)", c_data.get("stream_url") or "")
                            c_data["streamer_name"] = m_tw.group(1) if m_tw else ""
                        elif "kick" in low:
                            c_data["streamer_platform"] = "kick"
                            c_data["streamer_name"] = ""
                        elif "yt_" in low or "youtu" in low:
                            c_data["streamer_platform"] = "youtube"
                            c_data["streamer_name"] = ""
                        else:
                            c_data["streamer_platform"] = "live"
                            c_data["streamer_name"] = ""

                        _attach_stream_info(c_data, meta)
                        _enrich_clip_crop(c_data)
                        loaded_clips.append(c_data)
                except Exception:
                    pass
            loaded_clips.sort(key=lambda c: (float(c.get("created_at") or 0.0), c.get("filename") or ""), reverse=True)
            _live_clips_cache = loaded_clips
            _live_clips_cache_time = now
            clips = loaded_clips

    cfg = load_config()
    saved_sens = cfg.get("signals", {}).get("live_sensitivity", 2.2)
    return {"sessions": sessions, "clips": clips, "sensitivity": saved_sens}


class LiveSensIn(BaseModel):
    sensitivity: float


@app.post("/api/live/sensitivity")
def live_set_sensitivity(body: LiveSensIn):
    val = float(body.sensitivity)
    save_user_override("signals", {"live_sensitivity": val})
    updated = 0
    for v in _live_sessions.values():
        c = v.get("clipper")
        if c and hasattr(c, "update_sensitivity"):
            c.update_sensitivity(val)
            updated += 1
    return {"ok": True, "sensitivity": val, "sessions_updated": updated}


@app.post("/api/live")
def live_start(body: LiveIn):
    from clipper.live import LiveStreamClipper
    target_url = body.url.strip()

    # Prevent duplicate live sessions if already running
    for existing_sid, s in list(_live_sessions.items()):
        if s.get("url", "").strip() == target_url:
            c = s.get("clipper")
            t = s.get("thread")
            if c and (t and t.is_alive() or not getattr(c, "is_paused", False)):
                return {"id": existing_sid, "existing": True}

    camp = _campaign_or_none(body.campaign_id)
    lc = LiveStreamClipper(
        stream_url=target_url,
        quality=body.quality or "data_saver",
        preset_name=body.preset or "classic_yellow",
        campaign=camp,
        sensitivity=float(body.sensitivity or 2.2),
    )
    t = threading.Thread(target=lc.run_loop, daemon=True, name=f"live-{lc.stream_id}")
    t.start()
    clean_sid = re.sub(r"[^a-zA-Z0-9_]", "", lc.stream_id)[:10]
    sid = f"{int(time.time())}_{clean_sid}"
    _live_sessions[sid] = {"url": target_url, "clipper": lc, "thread": t, "started": time.strftime("%H:%M")}
    _save_active_sessions()
    return {"id": sid}


@app.delete("/api/live/{sid}")
def live_stop(sid: str):
    s = _live_sessions.pop(sid, None)
    # If not found directly by sid, check by stream_id or url
    if not s:
        for k, v in list(_live_sessions.items()):
            c = v.get("clipper")
            if k == sid or (c and getattr(c, "stream_id", None) == sid) or v.get("url") == sid:
                s = _live_sessions.pop(k, None)
                break

    if s:
        c = s.get("clipper")
        if c:
            c.stop()
            try:
                if hasattr(c, "state_file") and os.path.isfile(c.state_file):
                    with open(c.state_file, "r", encoding="utf-8") as f:
                        st = json.load(f)
                    st["status"] = "stopped"
                    st["is_active"] = False
                    st["is_stopped"] = True
                    st["activity"] = "Capture stopped by user."
                    with open(c.state_file, "w", encoding="utf-8") as f:
                        json.dump(st, f, indent=2)
            except Exception:
                pass
    _save_active_sessions()
    return {"ok": True}


@app.post("/api/live/{sid}/pause")
def live_pause(sid: str):
    s = _live_sessions.get(sid)
    if not s:
        raise HTTPException(404, "Session not found")
    c = s.get("clipper")
    if c and hasattr(c, "pause"):
        c.pause("Paused by user")
    _save_active_sessions()
    return {"ok": True, "paused": True}


@app.post("/api/live/{sid}/resume")
def live_resume(sid: str):
    s = _live_sessions.get(sid)
    if not s:
        raise HTTPException(404, "Session not found")
    c = s.get("clipper")
    if c and hasattr(c, "resume"):
        c.resume()
    if s.get("thread") is None or not s["thread"].is_alive():
        t = threading.Thread(target=c.run_loop, daemon=True, name=f"live-{c.stream_id}")
        t.start()
        s["thread"] = t
    _save_active_sessions()
    return {"ok": True, "paused": False}


@app.post("/api/live/{sid}/save")
def live_save_recording(sid: str):
    s = _live_sessions.get(sid)
    if not s:
        raise HTTPException(404, "Session not found")
    c = s.get("clipper")
    if not c or not os.path.isfile(c.buffer_file):
        raise HTTPException(404, "Buffer recording file not found")
    rec_dir = os.path.join(ROOT, "clips", "recordings")
    os.makedirs(rec_dir, exist_ok=True)
    ts_now = time.strftime("%Y%m%d_%H%M%S")
    clean_id = re.sub(r"[^a-zA-Z0-9_]", "", c.stream_id)[:15]
    dest_name = f"recording_{clean_id}_{ts_now}.ts"
    dest_path = os.path.join(rec_dir, dest_name)
    shutil.copyfile(c.buffer_file, dest_path)
    rel_path = os.path.join("clips", "recordings", dest_name).replace("\\", "/")
    size_mb = round(os.path.getsize(dest_path) / (1024 * 1024), 1)
    return {"ok": True, "path": rel_path, "filename": dest_name, "size_mb": size_mb}


@app.post("/api/live/clips/{filename}/status")
def live_clip_status(filename: str, body: ClipStatus):
    """Keep / reject a live clip (saved in its metadata file next to the video)."""
    global _live_clips_cache_time
    clean = os.path.basename(filename)
    base = os.path.splitext(clean)[0]
    hits = glob.glob(os.path.join(ROOT, "clips", "live", "*", f"{glob.escape(base)}_metadata.json"))
    if not hits:
        raise HTTPException(404, "Couldn't find this clip's details file")
    status = (body.status or "").upper()
    if status not in ("KEPT", "REJECTED", "PENDING"):
        raise HTTPException(400, "Status must be KEPT, REJECTED or PENDING")
    path = hits[0]
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["status"] = status
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, path)
    _live_clips_cache_time = 0.0  # show it on the next refresh
    return {"ok": True, "status": status}


@app.delete("/api/live/clips/{filename}")
def live_delete_clip(filename: str, purge: bool = False):
    """Delete clip media file to reclaim storage while permanently preserving AI rating & taste data."""
    base = os.path.splitext(filename)[0]
    clean_fn = os.path.basename(filename)
    deleted = 0
    freed_bytes = 0
    meta = None
    meta_path = None

    matched_files = glob.glob(os.path.join(ROOT, "clips", "live", "*", f"{base}*"))
    for f in matched_files:
        if f.endswith("_metadata.json") or f.endswith(".json"):
            try:
                with open(f, "r", encoding="utf-8") as fp:
                    meta = json.load(fp)
                meta_path = f
            except Exception:
                pass

    # 1. Permanently preserve feedback and learning metadata in ai_feedback.json
    feedback_file = os.path.join(ROOT, "data", "ai_feedback.json")
    os.makedirs(os.path.dirname(feedback_file), exist_ok=True)
    feedback_data = []
    if os.path.isfile(feedback_file):
        try:
            with open(feedback_file, "r", encoding="utf-8") as fp:
                feedback_data = json.load(fp)
        except Exception:
            feedback_data = []
    prev_entry = next((e for e in feedback_data if os.path.basename(e.get("filename", "")) == clean_fn), {})

    user_rating = (meta or {}).get("user_rating", 0) or prev_entry.get("rating", 0)
    user_tag = (meta or {}).get("user_tag") or prev_entry.get("tag") or ("space_saving_deletion" if user_rating >= 3 else "deleted_by_user")
    entry = {
        "filename": clean_fn,
        "rating": user_rating if user_rating > 0 else 1,
        "tag": user_tag,
        "notes": (meta or {}).get("user_notes") or prev_entry.get("notes", "Media removed to free disk storage"),
        "hook_title": (meta or {}).get("hook_title") or prev_entry.get("hook_title", ""),
        "transcript": (meta or {}).get("transcript") or prev_entry.get("transcript", ""),
        "duration": (meta or {}).get("duration") or prev_entry.get("duration", 0),
        "sub_scores": (meta or {}).get("sub_scores") or prev_entry.get("sub_scores"),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "media_deleted": True,
    }

    feedback_data = [e for e in feedback_data if os.path.basename(e.get("filename", "")) != clean_fn]
    feedback_data.insert(0, entry)
    with open(feedback_file, "w", encoding="utf-8") as fp:
        json.dump(feedback_data[:500], fp, indent=2)

    # 2. Delete heavy video/audio media files
    for f in matched_files:
        ext = os.path.splitext(f)[1].lower()
        if purge or ext in (".mp4", ".ts", ".mkv", ".mov", ".wav", ".aac"):
            try:
                if os.path.isfile(f):
                    sz = os.path.getsize(f)
                    os.remove(f)
                    deleted += 1
                    freed_bytes += sz
            except Exception:
                pass

    freed_mb = round(freed_bytes / (1024 * 1024), 1)

    # 3. If not purged, update lightweight metadata JSON to reflect media deletion
    if not purge and meta and meta_path and os.path.isfile(meta_path):
        try:
            if not meta.get("created_at"):
                meta["created_at"] = _get_clip_creation_time(meta_path, meta)
            meta["media_deleted"] = True
            meta["freed_mb"] = freed_mb
            meta["path"] = ""
            with open(meta_path, "w", encoding="utf-8") as fp:
                json.dump(meta, fp, indent=2)
        except Exception:
            pass

    # Update in-memory live clips cache
    global _live_clips_cache
    with _live_clips_cache_lock:
        if purge:
            _live_clips_cache = [c for c in _live_clips_cache if c.get("filename") != clean_fn and os.path.basename(c.get("path", "")) != clean_fn]
        else:
            for c in _live_clips_cache:
                if c.get("filename") == clean_fn or os.path.basename(c.get("path", "")) == clean_fn:
                    c["media_deleted"] = True
                    c["freed_mb"] = freed_mb
                    c["path"] = ""
                    break

    return {
        "ok": True,
        "deleted": deleted,
        "freed_mb": freed_mb,
        "feedback_preserved": True,
        "filename": clean_fn,
    }


class ClipFeedbackIn(BaseModel):
    filename: str
    rating: int  # 1 to 5
    tag: Optional[str] = None
    notes: Optional[str] = None


@app.post("/api/clips/feedback")
def clip_feedback(body: ClipFeedbackIn):
    """Save user rating and feedback tag for a clip to train the local AI judge."""
    clean_fn = os.path.basename(body.filename)
    base = os.path.splitext(clean_fn)[0]
    updated_meta = None

    # Targeted search across clips/live/ date directories first, then job dirs
    matched_files = glob.glob(os.path.join(ROOT, "clips", "live", "*", f"{base}*_metadata.json"))
    if not matched_files:
        matched_files = glob.glob(os.path.join(ROOT, "clips", "live", "*", f"{base}*.json"))
    if not matched_files:
        matched_files = glob.glob(os.path.join(ROOT, "clips", "job_*", f"{base}*.json"))
    if not matched_files:
        matched_files = glob.glob(os.path.join(ROOT, "clips", "**", f"*{base}*metadata.json"), recursive=True)
    if not matched_files:
        matched_files = glob.glob(os.path.join(ROOT, "clips", "**", f"{base}.json"), recursive=True)

    for f in matched_files:
        try:
            with open(f, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
            if not meta.get("created_at"):
                meta["created_at"] = _get_clip_creation_time(f, meta)
            if body.rating > 0:
                meta["user_rating"] = body.rating
            if body.tag is not None:
                meta["user_tag"] = body.tag
            if body.notes:
                meta["user_notes"] = body.notes
            with open(f, "w", encoding="utf-8") as fp:
                json.dump(meta, fp, indent=2)
            updated_meta = meta
            break
        except Exception:
            pass

    # Update in-memory live clips cache immediately in-place
    with _live_clips_cache_lock:
        for c in _live_clips_cache:
            if c.get("filename") == clean_fn or os.path.basename(c.get("path", "")) == clean_fn:
                if body.rating > 0:
                    c["user_rating"] = body.rating
                if body.tag is not None:
                    c["user_tag"] = body.tag
                if body.notes:
                    c["user_notes"] = body.notes
                break

    feedback_file = os.path.join(ROOT, "data", "ai_feedback.json")
    os.makedirs(os.path.dirname(feedback_file), exist_ok=True)
    feedback_data = []
    if os.path.isfile(feedback_file):
        try:
            with open(feedback_file, "r", encoding="utf-8") as fp:
                feedback_data = json.load(fp)
        except Exception:
            feedback_data = []

    prev_entry = next((e for e in feedback_data if os.path.basename(e.get("filename", "")) == clean_fn), {})
    final_rating = body.rating if body.rating > 0 else ((updated_meta or {}).get("user_rating") or prev_entry.get("rating", 0))
    final_tag = body.tag if body.tag is not None else ((updated_meta or {}).get("user_tag") or prev_entry.get("tag", ""))

    entry = {
        "filename": clean_fn,
        "rating": final_rating,
        "tag": final_tag,
        "notes": body.notes or prev_entry.get("notes", ""),
        "hook_title": (updated_meta or {}).get("hook_title", prev_entry.get("hook_title", "")),
        "transcript": (updated_meta or {}).get("transcript", prev_entry.get("transcript", "")),
        "duration": (updated_meta or {}).get("duration", prev_entry.get("duration", 0)),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    feedback_data = [e for e in feedback_data if os.path.basename(e.get("filename", "")) != clean_fn]
    feedback_data.insert(0, entry)

    with open(feedback_file, "w", encoding="utf-8") as fp:
        json.dump(feedback_data[:300], fp, indent=2)

    return {"ok": True, "filename": clean_fn, "rating": final_rating, "tag": final_tag, "total_feedback_samples": len(feedback_data)}


@app.get("/api/clips/feedback")
def get_feedback_dataset():
    """Retrieve the training dataset of user ratings."""
    feedback_file = os.path.join(ROOT, "data", "ai_feedback.json")
    if not os.path.isfile(feedback_file):
        return []
    try:
        with open(feedback_file, "r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception:
        return []


# ----------------------------------------------------------------- publish (accounts + plan)
class SocialAccountIn(BaseModel):
    id: Optional[str] = None
    name: str
    max_clips_per_day: int = 4
    schedule_slots: List[str] = ["11:00", "15:00", "19:00", "22:00"]
    chrome_profile: str = ""
    platforms: Dict[str, Any] = {}
    streamers: Optional[List[str]] = None      # clips of these streamers are planned to this account
    tiktok_mode: Optional[str] = None          # "direct" or "drafts"


class OpenIn(BaseModel):
    account_id: str
    urls: List[str] = []
    login: bool = False        # open the sign-in pages of the account's platforms instead


class SchedulePostIn(BaseModel):
    account_id: str
    clip_path: str
    title: Optional[str] = None
    description: Optional[str] = None
    scheduled_time: Optional[str] = None
    mode: str = "plan"                       # "plan" (you post, using each site's own scheduler) or "auto" (API upload)
    meta: Optional[Dict[str, Any]] = None    # the clip's generated captions (youtube_title, reels_caption, ...)
    source: Optional[Dict[str, Any]] = None  # {job, start, end, streamer}: stops the same moment going out twice


class AppIn(BaseModel):
    client_key: Optional[str] = None     # TikTok
    client_secret: Optional[str] = None  # TikTok
    audited: Optional[bool] = None       # TikTok approved the app (public posts)
    app_id: Optional[str] = None         # Meta
    app_secret: Optional[str] = None     # Meta


class PageIn(BaseModel):
    page_id: str


class AutoPlanIn(BaseModel):
    mode: str = "auto"
    only_kept: bool = True


class CredentialsIn(BaseModel):
    platform: str
    access_token: str
    page_id: Optional[str] = None       # Facebook Page
    ig_user_id: Optional[str] = None    # Instagram professional account


def _safe_clip_path(path: str) -> str:
    """Only clips inside the project's own folders may be published."""
    full = os.path.abspath(path if os.path.isabs(path) else os.path.join(ROOT, path))
    if not any(full.startswith(d + os.sep) for d in MEDIA_DIRS):
        raise HTTPException(400, "That file is outside the clips folders.")
    return full


@app.get("/api/social/accounts")
def get_social_accounts():
    out = []
    for aid, acc in load_accounts().items():
        item = dict(acc)
        item["id"] = aid
        item["today_count"] = get_daily_scheduled_count(aid)
        d, t = calculate_next_slot(aid)
        item["next_slot"] = f"{d}T{t}:00"
        item["connected"] = connection_state(aid)
        item["conn"] = connection_info(aid)
        out.append(item)
    return out


@app.get("/api/social/chrome-profiles")
def chrome_profiles():
    return list_chrome_profiles()


@app.post("/api/social/open")
def open_sites(body: OpenIn):
    """Open the account's sites in its own Chrome profile (where it is already logged in)."""
    acc = get_account(body.account_id)
    if not acc:
        raise HTTPException(404, "Account not found")
    urls = body.urls
    if body.login:
        urls = [LOGIN_LINKS[p] for p, v in (acc.get("platforms") or {}).items() if v.get("enabled") and p in LOGIN_LINKS]
    try:
        return open_in_profile(acc.get("chrome_profile") or "", urls)
    except ValueError as e:
        raise HTTPException(400, str(e))


def _studio_base(request: Request) -> str:
    # the sign-in pages send the browser back here; must match what is registered in each developer app
    return f"http://localhost:{request.url.port or 8765}"


@app.get("/api/social/info")
def social_info(request: Request):
    base = _studio_base(request)
    return {"links": PLATFORM_LINKS, "platforms": list(PLATFORMS), "has_client_secret": has_client_secret(),
            "apps": social_auth.apps_public(),
            "redirects": {"tiktok": social_auth.redirect_uri(base, "tiktok"), "meta": social_auth.redirect_uri(base, "meta")},
            "limits": {"per_account_day": PLATFORM_DAILY_CAP, "youtube_project_day": YOUTUBE_PROJECT_DAILY,
                       "tiktok_unaudited_accounts": TIKTOK_UNAUDITED_USERS}}


@app.post("/api/social/apps/{platform}")
def save_social_app(platform: str, body: AppIn):
    data = (body.model_dump if hasattr(body, "model_dump") else body.dict)()
    try:
        social_auth.save_app(platform, data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return social_auth.apps_public()


@app.get("/api/social/accounts/{aid}/connect/{platform}/start")
def start_connect(aid: str, platform: str, request: Request):
    """Link to the platform's own sign-in page. The browser comes back to /api/social/oauth/... when done."""
    if not get_account(aid):
        raise HTTPException(404, "Account not found")
    try:
        if platform == "tiktok":
            return {"url": social_auth.tiktok_login_url(aid, _studio_base(request))}
        if platform in ("meta", "facebook", "instagram"):
            return {"url": social_auth.meta_login_url(aid, _studio_base(request))}
    except ValueError as e:
        raise HTTPException(400, str(e))
    raise HTTPException(400, "Use the YouTube button for YouTube.")


def _oauth_page(title: str, text: str, ok: bool) -> HTMLResponse:
    color = "#4ADE80" if ok else "#F87171"
    return HTMLResponse(f"""<!doctype html><meta charset="utf-8"><title>{title}</title>
<body style="background:#212121;color:#ececec;font:15px system-ui;display:grid;place-items:center;height:100vh;margin:0">
<div style="max-width:440px;text-align:center"><h2 style="color:{color};font-weight:600">{title}</h2>
<p style="color:#a3a3a3">{text}</p><p style="color:#737373">You can close this tab and go back to Studio.</p></div>
<script>setTimeout(()=>{{try{{window.close()}}catch(e){{}}}},2500)</script></body>""", status_code=200 if ok else 400)


@app.get("/api/social/oauth/{platform}/callback")
def oauth_callback(platform: str, code: str = "", state: str = "", error: str = "", error_description: str = ""):
    import html as _html
    if error:
        return _oauth_page("Not connected", _html.escape(error_description or error), False)
    try:
        if platform == "tiktok":
            r = social_auth.finish_tiktok(state, code)
            return _oauth_page("TikTok connected", _html.escape(r.get("name") or "Signed in."), True)
        if platform == "meta":
            r = social_auth.finish_meta(state, code)
            pages = r.get("pages") or []
            if not pages:
                return _oauth_page("No Facebook Page found", "This login manages no Facebook Page. Instagram posting needs an "
                                   "Instagram professional account linked to a Facebook Page.", False)
            msg = ("Connected " + _html.escape(pages[0]["page_name"] or "") + (" and @" + _html.escape(pages[0]["ig_username"])
                   if pages[0].get("ig_username") else " (no Instagram linked to this Page)")) if len(pages) == 1 \
                else f"{len(pages)} Pages found. Pick which one this account uses in Studio."
            return _oauth_page("Meta connected", msg, True)
    except (ValueError, RuntimeError) as e:
        return _oauth_page("Not connected", _html.escape(str(e)), False)
    return _oauth_page("Not connected", "Unknown platform.", False)


@app.get("/api/social/accounts/{aid}/meta-pages")
def get_meta_pages(aid: str):
    return social_auth.meta_login_pages(aid)


@app.post("/api/social/accounts/{aid}/meta-page")
def pick_meta_page(aid: str, body: PageIn):
    try:
        return social_auth.choose_meta_page(aid, body.page_id)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/social/auto-plan")
def run_auto_plan(body: AutoPlanIn):
    """Plan every kept, unplanned clip onto the account made for its streamer."""
    lib = [c for c in clip_library() if not c.get("used")]
    for c in lib:
        c["full_path"] = _safe_clip_path(c["path"])
    return auto_plan(lib, mode=body.mode if body.mode in ("plan", "auto") else "auto", only_kept=body.only_kept)


@app.post("/api/social/accounts")
def upsert_social_account(body: SocialAccountIn):
    data = (body.model_dump if hasattr(body, "model_dump") else body.dict)(exclude={"id"})
    saved_id = upsert_account(body.id, data)
    return {"id": saved_id, "account": get_account(saved_id)}


@app.delete("/api/social/accounts/{aid}")
def remove_social_account(aid: str):
    return {"ok": delete_account(aid)}


@app.post("/api/social/client-secret")
async def upload_client_secret(file: UploadFile = File(...)):
    try:
        save_client_secret(await file.read())
    except (ValueError, json.JSONDecodeError) as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.post("/api/social/accounts/{aid}/connect/youtube")
def connect_youtube_account(aid: str):
    """Opens Google's sign-in page in the browser; the login is saved when the user finishes."""
    if not get_account(aid):
        raise HTTPException(404, "Account not found")
    if not has_client_secret():
        raise HTTPException(400, "Add the Google client file first.")

    def run():
        try:
            connect_youtube(aid)
        except Exception as e:  # noqa: BLE001
            print(f"[publish] YouTube sign-in failed: {e}")
    threading.Thread(target=run, daemon=True, name="yt-signin").start()
    return {"ok": True}


@app.post("/api/social/accounts/{aid}/credentials")
def save_account_credentials(aid: str, body: CredentialsIn):
    if not get_account(aid):
        raise HTTPException(404, "Account not found")
    if body.platform == "facebook" and body.page_id:
        save_credentials(aid, "facebook", {"access_token": body.access_token, "page_id": body.page_id})
    elif body.platform == "instagram" and body.ig_user_id:
        save_credentials(aid, "instagram", {"access_token": body.access_token, "ig_user_id": body.ig_user_id})
    elif body.platform == "tiktok":
        save_credentials(aid, "tiktok", {"access_token": body.access_token})
    else:
        raise HTTPException(400, "Missing the Page ID / Instagram user ID for that platform.")
    return {"ok": True, "connected": connection_state(aid)}


@app.delete("/api/social/accounts/{aid}/connect/{platform}")
def disconnect_account(aid: str, platform: str):
    if platform not in PLATFORMS:
        raise HTTPException(400, "Unknown platform")
    ok = disconnect(aid, platform)
    return {"ok": ok, "connected": connection_state(aid)}


@app.get("/api/social/queue")
def get_social_queue():
    return queue_view()


@app.post("/api/social/schedule")
def schedule_post(body: SchedulePostIn):
    clip = _safe_clip_path(body.clip_path)
    try:
        return schedule_clip_to_account(
            account_id=body.account_id, clip_path=clip, title=body.title,
            description=body.description, target_time_iso=body.scheduled_time, mode=body.mode, meta=body.meta,
            source=body.source)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Could not add to the plan: {e}")


@app.post("/api/social/queue/{pid}/{platform}/{action}")
def update_platform(pid: str, platform: str, action: str):
    if action in ("posted", "unposted"):
        ok = mark_platform(pid, platform, action == "posted")
    elif action == "retry":
        ok = retry_platform(pid, platform)
    else:
        raise HTTPException(400, "Unknown action")
    if not ok:
        raise HTTPException(404, "Nothing to update")
    return {"ok": True}


@app.delete("/api/social/queue/{pid}")
def cancel_scheduled_post(pid: str):
    return {"ok": delete_schedule_entry(pid)}


@app.post("/api/social/reveal")
def reveal_clip(body: Dict[str, str]):
    """Open Explorer with the clip selected, so it can be picked in the platform's upload box."""
    full = _safe_clip_path(body.get("path", ""))
    if not os.path.isfile(full):
        raise HTTPException(404, "Clip file not found")
    if hasattr(os, "startfile"):
        subprocess.Popen(["explorer", "/select,", full])
    return {"ok": True, "folder": os.path.dirname(full)}


@app.post("/api/social/upload-file")
async def upload_custom_clip(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".mp4", ".mov", ".mkv", ".webm"):
        raise HTTPException(400, "Supported formats: .mp4, .mov, .mkv, .webm")
    upload_dir = os.path.join(ROOT, "clips", "custom_uploads")
    os.makedirs(upload_dir, exist_ok=True)
    safe_name = os.path.basename(file.filename).replace(" ", "_")
    target_path = os.path.join(upload_dir, safe_name)
    base, fext = os.path.splitext(safe_name)
    counter = 1
    while os.path.exists(target_path):
        target_path = os.path.join(upload_dir, f"{base}_{counter}{fext}")
        counter += 1
    with open(target_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"ok": True, "filename": os.path.basename(target_path),
            "path": os.path.relpath(target_path, ROOT).replace("\\", "/"), "full_path": target_path}


def _job_streamer(j: Dict[str, Any]) -> str:
    """Who the clip is of: the campaign's streamer, the YouTube channel, or the Twitch/Kick name."""
    from clipper.social import streamer_from_url
    camp = j.get("campaign") or {}
    return (camp.get("streamer") or j.get("channel") or streamer_from_url(j.get("vod_input") or "") or "").strip()


@app.get("/api/social/library")
def clip_library():
    """Every clip that can be planned: rendered job clips, live clips, plus files dropped in from Explorer."""
    taken = {os.path.normpath(os.path.abspath(e.get("clip_path", ""))).lower() for e in queue_view() if e["status"] != "FAILED"}
    out = []
    for j in sorted(load_jobs().values(), key=lambda x: x.get("created_at") or "", reverse=True):
        if j.get("is_dev_test"):
            continue
        streamer = _job_streamer(j)
        for c in (j.get("clips") or []):
            p = c.get("path")
            if not p or c.get("status") == "REJECTED":
                continue
            full = os.path.abspath(p if os.path.isabs(p) else os.path.join(ROOT, p))
            if os.path.isfile(full):
                out.append({"path": p, "name": os.path.basename(p), "title": c.get("hook_title") or "", "job": j["id"],
                            "kept": c.get("status") == "KEPT", "meta": c.get("platforms") or {},
                            "streamer": streamer,
                            "source": {"job": j["id"], "start": c.get("start_seconds"), "end": c.get("end_seconds"),
                                       "streamer": streamer},
                            "used": os.path.normpath(full).lower() in taken})
    # live clips (each live stream folder is one "job" for the same-moment rule)
    from clipper.social import streamer_from_url
    live_root = os.path.join(ROOT, "clips", "live")
    for mp in sorted(glob.glob(os.path.join(live_root, "*", "*_metadata.json")), reverse=True):
        try:
            with open(mp, "r", encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            continue
        full = m.get("path") or ""
        if full and not os.path.isfile(full):
            # the clips folder was moved or copied: the file sits next to its metadata
            near = os.path.join(os.path.dirname(mp), os.path.basename(full.replace("\\", "/")))
            full = near if os.path.isfile(near) else full
        if not full or not os.path.isfile(full) or m.get("status") == "REJECTED":
            continue
        try:
            rel = os.path.relpath(full, ROOT).replace("\\", "/")
        except ValueError:  # another drive on Windows
            rel = full
        _attach_stream_info(m, mp)
        sid = m.get("stream_id") or os.path.basename(os.path.dirname(mp))
        streamer = (m.get("streamer") or m.get("stream_channel") or streamer_from_url(m.get("stream_url") or "") or "").strip()
        out.append({"path": rel, "name": os.path.basename(full), "title": m.get("hook_title") or "", "job": f"live:{sid}",
                    "kept": m.get("status") == "KEPT", "meta": m.get("platforms") or {},
                    "streamer": streamer,
                    "source": {"job": f"live:{sid}", "start": m.get("start_seconds"), "end": m.get("end_seconds"),
                               "streamer": streamer},
                    "used": os.path.normpath(full).lower() in taken})
    cu = os.path.join(ROOT, "clips", "custom_uploads")
    if os.path.isdir(cu):
        for n in sorted(os.listdir(cu)):
            if n.lower().endswith((".mp4", ".mov", ".mkv", ".webm")):
                rel = os.path.join("clips", "custom_uploads", n).replace("\\", "/")
                full = os.path.join(cu, n)
                out.append({"path": rel, "name": n, "title": os.path.splitext(n)[0].replace("_", " "), "job": None, "kept": True,
                            "meta": {}, "used": os.path.normpath(full).lower() in taken})
    return out


# ----------------------------------------------------------------- bounties & rewards
class BountyIn(BaseModel):
    id: Optional[str] = None
    title: str
    streamer: Optional[str] = ""
    source: Optional[str] = "custom"
    source_name: Optional[str] = "Custom / Discord"
    payout_rate: Optional[str] = "$3.00 CPM"
    pool_size: Optional[str] = ""
    budget_remaining: Optional[str] = ""
    status: Optional[str] = "ACTIVE"
    platform: Optional[str] = "twitch"
    allowed_platforms: Optional[List[str]] = ["tiktok", "youtube", "instagram"]
    required_hashtags: Optional[List[str]] = []
    required_disclosure: Optional[str] = ""
    min_clip_length: Optional[int] = 15
    max_clip_length: Optional[int] = 60
    url: Optional[str] = ""
    rules_note: Optional[str] = ""
    assigned_account_id: Optional[str] = None


class LinkAccountIn(BaseModel):
    account_id: Optional[str] = None


@app.get("/api/bounties")
def get_bounties():
    return load_bounties()


@app.post("/api/bounties")
def create_or_update_bounty(body: BountyIn):
    data = (body.model_dump if hasattr(body, "model_dump") else body.dict)()
    bid = upsert_bounty(data)
    return {"id": bid, "bounty": get_bounty(bid)}


@app.delete("/api/bounties/{bid}")
def remove_bounty(bid: str):
    return {"ok": delete_bounty(bid)}


@app.post("/api/bounties/{bid}/import")
def import_bounty(bid: str, body: Optional[LinkAccountIn] = None):
    acc_id = body.account_id if body else None
    try:
        camp = import_bounty_as_campaign(bid, account_id=acc_id)
        return {"ok": True, "campaign": camp}
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.post("/api/bounties/{bid}/link-account")
def link_bounty(bid: str, body: LinkAccountIn):
    ok = link_bounty_account(bid, body.account_id)
    return {"ok": ok, "bounty": get_bounty(bid)}


def _start_ollama_in_background():
    """Studio opens -> Ollama is started too (hidden), so the AI judge can use its model."""
    llm = load_config().get("llm", {})
    if llm.get("autostart_ollama", True):
        threading.Thread(target=ensure_ollama_running, args=(llm.get("endpoint", "http://localhost:11434"),),
                         daemon=True, name="ollama-autostart").start()


if __name__ == "__main__":
    ensure_worker_running()
    _start_ollama_in_background()
    print("\n  CLIP AUTO Studio  ->  http://127.0.0.1:8765\n")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
