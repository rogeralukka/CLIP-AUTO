"""clipper/social.py - accounts, a post plan, and (optional) API upload for YouTube / Instagram / TikTok / Facebook.

Two ways to publish, and the first one is the default:

PLAN mode (default, free, nothing to log into here)
    Studio keeps the plan: which clip goes to which account, when, with the caption for every
    platform. At posting time you click "Open YouTube / TikTok / Meta", paste the caption, pick
    the file and use that site's OWN scheduler. Those schedulers run in the platform's cloud,
    so the laptop can be off once you have scheduled. You tick each platform "posted".

AUTO mode (advanced, needs a login per platform and has platform limits - see notes below)
    Studio uploads through the official APIs. What each platform really allows:
      * YouTube   - upload + status.publishAt (cloud-held). A Google API project that has not
                    passed Google's audit gets its uploads locked to private.
      * Facebook  - Page Reels with scheduled_publish_time (cloud-held).
      * Instagram - the API has no scheduling. Studio holds the post and publishes it at the
                    time while Studio is running.
      * TikTok    - the API has no scheduling and un-audited apps can only post private.

Every platform result is stored truthfully (PLANNED / UPLOADED_SCHEDULED / HELD / UPLOADED_PRIVATE /
PUBLISHED / POSTED / FAILED). A clip only counts against the daily limit and is only locked to an
account while at least one platform of that post did not fail.

Secrets (tokens, client secret) live in config/tokens/ and config/youtube_client_secret.json.
Both are git-ignored.
"""
import datetime
import json
import logging
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger("clipper.social")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT_DIR, "config")
TOKENS_DIR = os.path.join(CONFIG_DIR, "tokens")
CLIENT_SECRET_FILE = os.path.join(CONFIG_DIR, "youtube_client_secret.json")
ACCOUNTS_FILE = os.path.join(CONFIG_DIR, "social_accounts.yaml")
SCHEDULE_QUEUE_FILE = os.path.join(CONFIG_DIR, "scheduled_posts.json")

PLATFORMS = ("youtube", "instagram", "tiktok", "facebook")
DEFAULT_SLOTS = ["11:00", "15:00", "19:00", "22:00"]
GRAPH = "https://graph.facebook.com/v21.0"

# Where each platform's own scheduler lives (opened by the "Open" buttons).
PLATFORM_LINKS = {
    "youtube": "https://www.youtube.com/upload",
    "tiktok": "https://www.tiktok.com/tiktokstudio/upload",
    "instagram": "https://business.facebook.com/latest/home",
    "facebook": "https://business.facebook.com/latest/home",
}

# statuses
PLANNED, POSTED = "PLANNED", "POSTED"
UPLOADING, HELD = "UPLOADING", "HELD"
UPLOADED_SCHEDULED, UPLOADED_PRIVATE, PUBLISHED = "UPLOADED_SCHEDULED", "UPLOADED_PRIVATE", "PUBLISHED"
FAILED, SKIPPED = "FAILED", "SKIPPED"
_OK_STATES = {PLANNED, POSTED, UPLOADING, HELD, UPLOADED_SCHEDULED, UPLOADED_PRIVATE, PUBLISHED}

_lock = threading.RLock()


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _aware(iso: str) -> datetime.datetime:
    """Parse an ISO time. A time without a zone means the laptop's local time."""
    dt = datetime.datetime.fromisoformat(iso)
    return dt.astimezone() if dt.tzinfo is None else dt


def _now() -> datetime.datetime:
    return datetime.datetime.now().astimezone()


def _local_day(iso: str) -> str:
    return _aware(iso).date().isoformat()


def _norm(p: str) -> str:
    return os.path.normpath(os.path.abspath(p or "")).lower()


def _empty_platforms() -> Dict[str, Dict[str, Any]]:
    return {p: {"enabled": False, "handle": ""} for p in PLATFORMS}


def _token_path(account_id: str, platform: str) -> str:
    return os.path.join(TOKENS_DIR, f"{platform}_{account_id}.json")


# ---------------------------------------------------------------------------
# accounts (no secrets in here - this file is just names and handles)
# ---------------------------------------------------------------------------

# Made-up test accounts an earlier build left in the account list. They never had a login.
_FAKE_HANDLES = {"kaidailyclips", "kaicenat_highlights", "kaireels_daily", "kai daily moments"}


def _is_leftover_fake(aid: str, acc: Dict[str, Any]) -> bool:
    handles = {str((v or {}).get("handle") or "").strip().lstrip("@").lower()
               for v in (acc.get("platforms") or {}).values() if isinstance(v, dict)}
    if not handles & _FAKE_HANDLES:
        return False
    has_login = any(os.path.isfile(_token_path(aid, p)) for p in PLATFORMS + ("meta_login",)) or \
        os.path.isfile(os.path.join(TOKENS_DIR, f"yt_token_{aid}.json"))
    return not has_login


def load_accounts() -> Dict[str, Dict[str, Any]]:
    if not os.path.isfile(ACCOUNTS_FILE):
        return {}
    try:
        with open(ACCOUNTS_FILE, "r", encoding="utf-8") as f:
            accounts = (yaml.safe_load(f) or {}).get("accounts") or {}
    except Exception as e:
        logger.error("Error loading %s: %s", ACCOUNTS_FILE, e)
        return {}
    fake = [aid for aid, acc in accounts.items() if isinstance(acc, dict) and _is_leftover_fake(aid, acc)]
    if fake:
        for aid in fake:
            del accounts[aid]
        save_accounts(accounts)
        _drop_posts_for(set(fake))
        logger.info("Removed %d made-up test account(s): %s", len(fake), ", ".join(fake))
    return accounts


def _drop_posts_for(account_ids: set) -> None:
    """Plan entries of removed made-up accounts (nothing was ever uploaded for them)."""
    try:
        posts = load_schedule_queue()
        keep = [p for p in posts if not (isinstance(p, dict) and p.get("account_id") in account_ids)]
        if len(keep) != len(posts):
            save_schedule_queue(keep)
    except Exception as e:
        logger.warning("Could not tidy the plan after removing test accounts: %s", e)


def save_accounts(accounts: Dict[str, Dict[str, Any]]) -> None:
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(ACCOUNTS_FILE, "w", encoding="utf-8") as f:
        yaml.safe_dump({"accounts": accounts}, f, sort_keys=False, allow_unicode=True)


def get_account(account_id: str) -> Optional[Dict[str, Any]]:
    return load_accounts().get(account_id)


def upsert_account(account_id: Optional[str], data: Dict[str, Any]) -> str:
    """Create or update an account. Only names, handles, limit and times are stored here."""
    accounts = load_accounts()
    aid = (account_id or "").strip() or f"acc_{uuid.uuid4().hex[:8]}"   # unique even when made in the same second
    acc = accounts.get(aid, {})
    for k in ("name", "max_clips_per_day", "schedule_slots", "chrome_profile", "tiktok_mode"):
        if k in data and data[k] not in (None, ""):
            acc[k] = data[k]
    if "streamers" in data and data["streamers"] is not None:
        raw = data["streamers"]
        items = raw if isinstance(raw, list) else str(raw).split(",")
        acc["streamers"] = [x.strip() for x in items if str(x).strip()]
    if isinstance(data.get("platforms"), dict):
        plats = acc.get("platforms") or _empty_platforms()
        for p in PLATFORMS:
            if p in data["platforms"]:
                new = data["platforms"][p] or {}
                cur = plats.get(p) or {"enabled": False, "handle": ""}
                cur["enabled"] = bool(new.get("enabled", cur.get("enabled")))
                handle = new.get("handle", new.get("channel_name", new.get("account_name", new.get("page_name", cur.get("handle", "")))))
                cur["handle"] = str(handle or "").strip()
                plats[p] = cur
        acc["platforms"] = plats
    acc["id"] = aid
    acc.setdefault("name", "My account")
    acc.setdefault("max_clips_per_day", 4)
    acc.setdefault("schedule_slots", list(DEFAULT_SLOTS))
    acc.setdefault("chrome_profile", "")
    acc.setdefault("streamers", [])
    acc.setdefault("tiktok_mode", "direct")
    if acc["tiktok_mode"] not in ("direct", "drafts"):
        acc["tiktok_mode"] = "direct"
    acc.setdefault("platforms", _empty_platforms())
    acc["max_clips_per_day"] = max(1, min(20, int(acc["max_clips_per_day"])))
    accounts[aid] = acc
    save_accounts(accounts)
    return aid


# ---------------------------------------------------------------------------
# one Chrome profile per account = log in once, stay logged in
# ---------------------------------------------------------------------------

LOGIN_LINKS = {
    "youtube": "https://www.youtube.com/",
    "tiktok": "https://www.tiktok.com/login",
    "instagram": "https://www.instagram.com/accounts/login/",
    "facebook": "https://www.facebook.com/login",
}
ALLOWED_OPEN = set(PLATFORM_LINKS.values()) | set(LOGIN_LINKS.values())


def find_chrome() -> Optional[str]:
    import shutil
    for base in (os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"), os.environ.get("LOCALAPPDATA")):
        if base:
            p = os.path.join(base, "Google", "Chrome", "Application", "chrome.exe")
            if os.path.isfile(p):
                return p
    return shutil.which("chrome") or shutil.which("google-chrome")


def list_chrome_profiles() -> List[Dict[str, str]]:
    """Chrome profiles on this computer: [{dir: 'Profile 2', name: 'Kai clips'}]. Read from Chrome's own Local State."""
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        return []
    path = os.path.join(base, "Google", "Chrome", "User Data", "Local State")
    try:
        with open(path, "r", encoding="utf-8") as f:
            cache = ((json.load(f).get("profile") or {}).get("info_cache")) or {}
    except Exception:
        return []
    return [{"dir": d, "name": (v or {}).get("name") or d} for d, v in sorted(cache.items())]


def open_in_profile(profile: str, urls: List[str]) -> Dict[str, Any]:
    """Open pages in the account's Chrome profile (or the normal browser when no profile is set)."""
    import subprocess
    urls = [u for u in dict.fromkeys(urls) if u in ALLOWED_OPEN]
    if not urls:
        raise ValueError("Nothing to open.")
    chrome = find_chrome()
    if chrome and profile:
        if profile not in {p["dir"] for p in list_chrome_profiles()}:
            raise ValueError("That Chrome profile no longer exists. Pick one again in Edit.")
        subprocess.Popen([chrome, f"--profile-directory={profile}", *urls])
        return {"opened": len(urls), "profile": profile}
    return {"opened": 0, "urls": urls}   # caller opens them in the normal browser


def delete_account(account_id: str) -> bool:
    accounts = load_accounts()
    if account_id not in accounts:
        return False
    del accounts[account_id]
    save_accounts(accounts)
    for p in PLATFORMS + ("meta_login",):
        try:
            os.remove(_token_path(account_id, p))
        except OSError:
            pass
    try:
        os.remove(os.path.join(TOKENS_DIR, f"yt_token_{account_id}.json"))
    except OSError:
        pass
    return True


# ---------------------------------------------------------------------------
# logins (stored apart from the account list)
# ---------------------------------------------------------------------------

def save_credentials(account_id: str, platform: str, creds: Dict[str, Any]) -> None:
    os.makedirs(TOKENS_DIR, exist_ok=True)
    path = _token_path(account_id, platform)
    clean = {k: str(v).strip() for k, v in creds.items() if v not in (None, "")}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def load_credentials(account_id: str, platform: str) -> Dict[str, Any]:
    path = _token_path(account_id, platform)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def disconnect(account_id: str, platform: str) -> bool:
    paths = [_token_path(account_id, platform)]
    if platform == "youtube":
        paths += [os.path.join(TOKENS_DIR, f"yt_token_{account_id}.json"), _token_path(account_id, "youtube_meta")]
    removed = False
    for path in paths:
        try:
            os.remove(path)
            removed = True
        except OSError:
            pass
    return removed


def streamer_from_url(url: str) -> str:
    """The channel name in a Twitch / Kick / YouTube @handle link, or ''."""
    import re
    u = (url or "").strip()
    m = re.search(r"(?:twitch\.tv|kick\.com)/([A-Za-z0-9_]+)", u)
    if m and m.group(1).lower() not in ("videos", "video", "clip", "clips"):
        return m.group(1)
    m = re.search(r"youtube\.com/@([A-Za-z0-9_.-]+)", u)
    return m.group(1) if m else ""


def connection_state(account_id: str) -> Dict[str, bool]:
    """Which platforms have a login stored (only matters for AUTO mode)."""
    yt = os.path.isfile(os.path.join(TOKENS_DIR, f"yt_token_{account_id}.json")) or os.path.isfile(_token_path(account_id, "youtube"))
    ig = load_credentials(account_id, "instagram")
    fb = load_credentials(account_id, "facebook")
    tt = load_credentials(account_id, "tiktok")
    return {
        "youtube": yt,
        "instagram": bool(ig.get("access_token") and ig.get("ig_user_id")),
        "facebook": bool(fb.get("access_token") and fb.get("page_id")),
        "tiktok": bool(tt.get("access_token")),
    }


def connection_info(account_id: str) -> Dict[str, Dict[str, Any]]:
    """Per platform: connected?, the connected channel/page/@name, and a warning if the login
    runs out soon. Shown on the account so you can see which real account each one posts to."""
    state = connection_state(account_id)
    out: Dict[str, Dict[str, Any]] = {}
    now = time.time()
    for p in PLATFORMS:
        c = load_credentials(account_id, p) if p != "youtube" else load_credentials(account_id, "youtube_meta")
        info: Dict[str, Any] = {"connected": bool(state.get(p)), "name": c.get("name", ""), "warn": ""}
        exp = c.get("expires_at")
        if p == "tiktok":
            exp = c.get("refresh_expires_at") or exp
        try:
            exp = int(float(exp)) if exp not in (None, "") else None
        except ValueError:
            exp = None
        if state.get(p) and exp:
            days = (exp - now) / 86400
            info["expires_at"] = exp
            if days < 0:
                info["warn"] = "Login ran out. Connect again."
            elif days < 7:
                info["warn"] = f"Login runs out in {max(1, int(days))} day(s). Connect again to renew it."
        if state.get(p) and p in ("instagram", "facebook") and c.get("via") != "oauth":
            info["warn"] = info["warn"] or "Connected with a pasted token. Use Connect so Studio can see when it runs out."
        if p == "tiktok" and state.get(p) and not c.get("refresh_token"):
            info["warn"] = info["warn"] or "Pasted token: TikTok tokens last 24 h. Use Connect so Studio can renew it."
        out[p] = info
    return out


def has_client_secret() -> bool:
    return os.path.isfile(CLIENT_SECRET_FILE)


def save_client_secret(raw: bytes) -> None:
    """Store the Google OAuth client file after checking it really is one."""
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or not (data.get("installed") or data.get("web")):
        raise ValueError("That file is not a Google OAuth client file (it needs an 'installed' section). "
                         "Create an OAuth client of type 'Desktop app' and download its JSON.")
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CLIENT_SECRET_FILE, "wb") as f:
        f.write(raw)
    try:
        os.chmod(CLIENT_SECRET_FILE, 0o600)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# the plan (queue)
# ---------------------------------------------------------------------------

def load_schedule_queue() -> List[Dict[str, Any]]:
    with _lock:
        if not os.path.isfile(SCHEDULE_QUEUE_FILE):
            return []
        try:
            with open(SCHEDULE_QUEUE_FILE, "r", encoding="utf-8") as f:
                return json.load(f) or []
        except Exception as e:
            logger.error("Error reading %s: %s", SCHEDULE_QUEUE_FILE, e)
            return []


def save_schedule_queue(queue: List[Dict[str, Any]]) -> None:
    with _lock:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        tmp = SCHEDULE_QUEUE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(queue, f, indent=2)
        os.replace(tmp, SCHEDULE_QUEUE_FILE)


def entry_status(entry: Dict[str, Any]) -> str:
    """One word for the whole post, worked out from what each platform really did."""
    states = [p.get("status") for p in (entry.get("platforms") or {}).values()]
    if not states:
        return "EMPTY"
    if all(s == FAILED for s in states):
        return "FAILED"
    if any(s == UPLOADING for s in states):
        return "UPLOADING"
    if any(s == FAILED for s in states):
        return "PARTIAL"
    if all(s in (POSTED, PUBLISHED) for s in states):
        return "DONE"
    if any(s in (HELD, UPLOADED_SCHEDULED) for s in states):
        return "SCHEDULED"
    if any(s == UPLOADED_PRIVATE for s in states):
        return "PRIVATE"
    return "TO POST"


def _is_active(entry: Dict[str, Any]) -> bool:
    """Does this post still use up a slot and keep its clip locked?"""
    return entry_status(entry) not in ("FAILED", "EMPTY")


def get_daily_scheduled_count(account_id: str, target_date_str: Optional[str] = None) -> int:
    day = target_date_str or _now().date().isoformat()
    n = 0
    for post in load_schedule_queue():
        if post.get("account_id") == account_id and _is_active(post):
            try:
                if _local_day(post.get("scheduled_time") or "") == day:
                    n += 1
            except ValueError:
                continue
    return n


def get_assigned_clip_account(clip_path: str) -> Optional[str]:
    want = _norm(clip_path)
    for post in load_schedule_queue():
        if _is_active(post) and _norm(post.get("clip_path")) == want:
            return post.get("account_id")
    return None


def delete_schedule_entry(post_id: str) -> bool:
    with _lock:
        queue = load_schedule_queue()
        keep = [p for p in queue if p.get("id") != post_id]
        if len(keep) == len(queue):
            return False
        save_schedule_queue(keep)
        return True


def calculate_next_slot(account_id: str) -> Tuple[str, str]:
    """First free (date, HH:MM) for an account that respects its daily limit, looking up to 30 days ahead."""
    acc = get_account(account_id) or {}
    max_per_day = int(acc.get("max_clips_per_day", 4))
    slots = sorted(acc.get("schedule_slots") or DEFAULT_SLOTS)
    now = _now()
    taken: Dict[str, set] = {}
    for post in load_schedule_queue():
        if post.get("account_id") == account_id and _is_active(post):
            try:
                dt = _aware(post["scheduled_time"])
            except (KeyError, ValueError):
                continue
            taken.setdefault(dt.date().isoformat(), set()).add(dt.strftime("%H:%M"))
    for add in range(0, 31):
        day = (now + datetime.timedelta(days=add)).date()
        used = taken.get(day.isoformat(), set())
        if len(used) >= max_per_day:
            continue
        for s in slots:
            h, m = map(int, s.split(":"))
            slot_dt = now.replace(year=day.year, month=day.month, day=day.day, hour=h, minute=m, second=0, microsecond=0)
            if slot_dt > now + datetime.timedelta(minutes=15) and s not in used:
                return day.isoformat(), s
    day = (now + datetime.timedelta(days=1)).date().isoformat()
    return day, slots[0] if slots else "12:00"


# ---------------------------------------------------------------------------
# captions per platform
# ---------------------------------------------------------------------------

def build_captions(title: str, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, str]]:
    """Per-platform title/caption, from the clip's generated captions when there are some."""
    m = meta or {}
    title = (title or "").strip() or "Clip"
    yt_title = m.get("youtube_title") or title
    if "#shorts" not in yt_title.lower():
        yt_title = f"{yt_title[:90]} #Shorts"
    reels = m.get("reels_caption") or title
    return {
        "youtube": {"title": yt_title[:100], "text": m.get("youtube_description") or title},
        "instagram": {"title": "", "text": reels},
        "facebook": {"title": "", "text": reels},
        "tiktok": {"title": "", "text": m.get("tiktok_caption") or title},
    }


# ---------------------------------------------------------------------------
# platform connectors (AUTO mode)
# ---------------------------------------------------------------------------

def connect_youtube(account_id: str) -> None:
    """Run Google's sign-in in the browser. Blocks until the user finishes, so call it in a thread."""
    from google_auth_oauthlib.flow import InstalledAppFlow
    if not has_client_secret():
        raise FileNotFoundError("Google client file missing. Add it first (Publish -> account -> Auto-upload).")
    flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRET_FILE, YT_SCOPES)
    creds = flow.run_local_server(port=0, prompt="consent")
    os.makedirs(TOKENS_DIR, exist_ok=True)
    with open(os.path.join(TOKENS_DIR, f"yt_token_{account_id}.json"), "w", encoding="utf-8") as f:
        f.write(creds.to_json())
    # which channel this login posts to (so many accounts can't get mixed up)
    try:
        yt = _youtube_service(account_id)
        items = yt.channels().list(part="snippet", mine=True).execute().get("items") or []
        if items:
            save_credentials(account_id, "youtube_meta", {"name": items[0]["snippet"].get("title", ""),
                                                          "channel_id": items[0].get("id", "")})
    except Exception as e:  # noqa: BLE001
        logger.info("Could not read the YouTube channel name: %s", e)


YT_SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.readonly"]


def _youtube_service(account_id: str):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    token_file = os.path.join(TOKENS_DIR, f"yt_token_{account_id}.json")
    if not os.path.isfile(token_file):
        raise PermissionError("YouTube is not connected for this account.")
    creds = Credentials.from_authorized_user_file(token_file)   # keeps the scopes it was granted
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            with open(token_file, "w", encoding="utf-8") as f:
                f.write(creds.to_json())
        else:
            raise PermissionError("YouTube login expired. Connect it again.")
    return build("youtube", "v3", credentials=creds)


def upload_to_youtube(account_id: str, video_path: str, title: str, description: str,
                      tags: Optional[List[str]] = None, schedule_iso: Optional[str] = None) -> Dict[str, Any]:
    from googleapiclient.http import MediaFileUpload
    yt = _youtube_service(account_id)
    status: Dict[str, Any] = {"selfDeclaredMadeForKids": False}
    if schedule_iso:
        status["privacyStatus"] = "private"
        status["publishAt"] = _aware(schedule_iso).astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        status["privacyStatus"] = "public"
    body = {"snippet": {"title": title[:100], "description": description[:5000],
                        "tags": tags or ["Shorts", "Gaming"], "categoryId": "20"}, "status": status}
    request = yt.videos().insert(part="snippet,status", body=body,
                                 media_body=MediaFileUpload(video_path, chunksize=-1, resumable=True))
    response = None
    while response is None:
        _, response = request.next_chunk()
    vid = response.get("id")
    got = (response.get("status") or {})
    # Google locks uploads from projects it has not audited to private (and drops publishAt).
    if (not schedule_iso and got.get("privacyStatus") == "private") or (schedule_iso and not got.get("publishAt")):
        return {"status": UPLOADED_PRIVATE, "url": f"https://youtu.be/{vid}", "external_id": vid,
                "note": "YouTube kept it PRIVATE: your Google project has not been audited by Google yet. "
                        "Open YouTube Studio to make it public or schedule it, and apply for the API audit."}
    return {"status": UPLOADED_SCHEDULED if schedule_iso else PUBLISHED, "url": f"https://youtu.be/{vid}", "external_id": vid,
            "note": "Goes public at the set time (YouTube holds it)." if schedule_iso else "Published."}


def _graph_error(data: Dict[str, Any]) -> Optional[str]:
    err = data.get("error")
    if err:
        return str(err.get("message") or err)[:300]
    return None


def upload_to_facebook_reel(account_id: str, video_path: str, caption: str, schedule_iso: Optional[str] = None) -> Dict[str, Any]:
    import requests
    c = load_credentials(account_id, "facebook")
    token, page = c.get("access_token"), c.get("page_id")
    if not (token and page):
        raise PermissionError("Facebook Page ID / token not saved for this account.")
    start = requests.post(f"{GRAPH}/{page}/video_reels", params={"upload_phase": "start", "access_token": token}, timeout=30).json()
    if _graph_error(start) or not start.get("upload_url"):
        raise RuntimeError(_graph_error(start) or f"start failed: {start}")
    size = os.path.getsize(video_path)
    with open(video_path, "rb") as f:
        up = requests.post(start["upload_url"], headers={"Authorization": f"OAuth {token}", "offset": "0", "file_size": str(size)},
                           data=f, timeout=600).json()
    if not up.get("success", True) and _graph_error(up):
        raise RuntimeError(_graph_error(up))
    finish = {"upload_phase": "finish", "video_id": start["video_id"], "description": caption[:2000], "access_token": token}
    if schedule_iso:
        when = _aware(schedule_iso)
        if when < _now() + datetime.timedelta(minutes=10):
            raise ValueError("Facebook needs the time to be at least 10 minutes away.")
        finish.update(video_state="SCHEDULED", scheduled_publish_time=int(when.timestamp()))
    else:
        finish["video_state"] = "PUBLISHED"
    fin = requests.post(f"{GRAPH}/{page}/video_reels", params=finish, timeout=60).json()
    if _graph_error(fin) or fin.get("success") is False:
        raise RuntimeError(_graph_error(fin) or f"finish failed: {fin}")
    return {"status": UPLOADED_SCHEDULED if schedule_iso else PUBLISHED, "external_id": start["video_id"],
            "note": "Facebook holds it and publishes at the set time." if schedule_iso else "Published."}


def upload_to_instagram_reel(account_id: str, video_path: str, caption: str) -> Dict[str, Any]:
    """Publish a Reel now. Instagram's API cannot schedule, so Studio calls this when the time arrives."""
    import requests
    c = load_credentials(account_id, "instagram")
    token, ig = c.get("access_token"), c.get("ig_user_id")
    if not (token and ig):
        raise PermissionError("Instagram user ID / token not saved for this account.")
    cont = requests.post(f"{GRAPH}/{ig}/media", data={"media_type": "REELS", "upload_type": "resumable",
                                                      "caption": caption[:2200], "access_token": token}, timeout=30).json()
    if _graph_error(cont) or not cont.get("uri"):
        raise RuntimeError(_graph_error(cont) or f"container failed: {cont}")
    size = os.path.getsize(video_path)
    with open(video_path, "rb") as f:
        up = requests.post(cont["uri"], headers={"Authorization": f"OAuth {token}", "offset": "0", "file_size": str(size)},
                           data=f, timeout=600).json()
    if _graph_error(up):
        raise RuntimeError(_graph_error(up))
    for _ in range(60):  # wait until Instagram finishes processing
        st = requests.get(f"{GRAPH}/{cont['id']}", params={"fields": "status_code", "access_token": token}, timeout=30).json()
        code = st.get("status_code")
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram could not process the video ({code}).")
        time.sleep(5)
    else:
        raise RuntimeError("Instagram took too long to process the video.")
    pub = requests.post(f"{GRAPH}/{ig}/media_publish", data={"creation_id": cont["id"], "access_token": token}, timeout=60).json()
    if _graph_error(pub) or not pub.get("id"):
        raise RuntimeError(_graph_error(pub) or f"publish failed: {pub}")
    return {"status": PUBLISHED, "external_id": pub["id"], "note": "Published."}


TT_API = "https://open.tiktokapis.com/v2"
TT_MIN_CHUNK, TT_MAX_CHUNK = 5 * 1024 * 1024, 64 * 1024 * 1024


def _tiktok_chunks(size: int) -> Tuple[int, int]:
    """(chunk_size, total_chunks) by TikTok's rules: one chunk if under 64 MB, else 10 MB chunks,
    the last chunk taking the remainder (it may be bigger than the others, up to 128 MB)."""
    if size <= TT_MAX_CHUNK:
        return size, 1
    chunk = 10 * 1024 * 1024
    return chunk, size // chunk


def _tiktok_headers(token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8"}


def upload_to_tiktok(account_id: str, video_path: str, title: str) -> Dict[str, Any]:
    """Post through TikTok's Content Posting API.

    Two ways, set per account (tiktok_mode):
      * "direct": posted on the profile. Until TikTok audits your app it is PRIVATE (SELF_ONLY),
        only 5 accounts per day can post through the app, and those accounts must be private.
      * "drafts": sent to the TikTok app's inbox; you open TikTok, finish and post it yourself.
    """
    import requests
    from .social_auth import refresh_tiktok, tiktok_audited
    refresh_tiktok(account_id)
    c = load_credentials(account_id, "tiktok")
    token = c.get("access_token")
    if not token:
        raise PermissionError("TikTok is not connected for this account.")
    acc = get_account(account_id) or {}
    mode = acc.get("tiktok_mode", "direct")
    size = os.path.getsize(video_path)
    chunk, total = _tiktok_chunks(size)
    source = {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": chunk, "total_chunk_count": total}

    if mode == "drafts":
        url = f"{TT_API}/post/publish/inbox/video/init/"
        body: Dict[str, Any] = {"source_info": source}
    else:
        # TikTok requires asking which privacy options this creator has before posting
        ci = requests.post(f"{TT_API}/post/publish/creator_info/query/", headers=_tiktok_headers(token), json={}, timeout=30).json()
        cdata = ci.get("data") or {}
        if (ci.get("error") or {}).get("code") not in (None, "ok"):
            raise RuntimeError(str((ci.get("error") or {}).get("message") or ci)[:300])
        options = cdata.get("privacy_level_options") or ["SELF_ONLY"]
        privacy = "PUBLIC_TO_EVERYONE" if (tiktok_audited() and "PUBLIC_TO_EVERYONE" in options) else "SELF_ONLY"
        if privacy not in options:
            privacy = options[0]
        url = f"{TT_API}/post/publish/video/init/"
        body = {"post_info": {"title": title[:2200], "privacy_level": privacy,
                              "disable_comment": False, "disable_duet": False, "disable_stitch": False},
                "source_info": source}
    init = requests.post(url, headers=_tiktok_headers(token), json=body, timeout=30).json()
    err = init.get("error") or {}
    data = init.get("data") or {}
    if err.get("code") not in (None, "ok") or not data.get("upload_url"):
        code = err.get("code", "")
        if code == "unaudited_client_can_only_post_to_private_accounts":
            raise RuntimeError("TikTok: your app is not audited yet, so this TikTok account must be set to Private "
                               "in the TikTok app before posting (or use 'Send to TikTok drafts').")
        if code == "spam_risk_too_many_posts":
            raise RuntimeError("TikTok says this account has posted too much today. Try tomorrow.")
        raise RuntimeError(str(err.get("message") or init)[:300])

    with open(video_path, "rb") as f:
        for i in range(total):
            start = i * chunk
            end = size - 1 if i == total - 1 else start + chunk - 1
            f.seek(start)
            part = f.read(end - start + 1)
            r = requests.put(data["upload_url"], data=part, timeout=600,
                             headers={"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(len(part)),
                                      "Content-Type": "video/mp4"})
            if r.status_code >= 300:
                raise RuntimeError(f"TikTok upload failed at part {i + 1}/{total} (HTTP {r.status_code}).")

    publish_id = data.get("publish_id")
    final = ""
    for _ in range(40):   # TikTok processes the video; ask how it went (up to ~3 min)
        time.sleep(5)
        st = requests.post(f"{TT_API}/post/publish/status/fetch/", headers=_tiktok_headers(token),
                           json={"publish_id": publish_id}, timeout=30).json()
        final = ((st.get("data") or {}).get("status")) or ""
        if final in ("PUBLISH_COMPLETE", "SEND_TO_USER_INBOX", "FAILED"):
            if final == "FAILED":
                raise RuntimeError("TikTok could not process the video: " + str((st.get("data") or {}).get("fail_reason") or ""))
            break
    if mode == "drafts":
        return {"status": UPLOADED_PRIVATE, "external_id": publish_id,
                "note": "In your TikTok inbox. Open the TikTok app, finish the post and publish it."}
    if body["post_info"]["privacy_level"] != "PUBLIC_TO_EVERYONE":
        return {"status": UPLOADED_PRIVATE, "external_id": publish_id,
                "note": "Posted as PRIVATE: TikTok only allows public posts once your app passes its audit. "
                        "Make it public in the TikTok app."}
    if final != "PUBLISH_COMPLETE":
        return {"status": UPLOADED_SCHEDULED, "external_id": publish_id,
                "note": "Uploaded. TikTok is still processing it; it will appear on the profile soon."}
    return {"status": PUBLISHED, "external_id": publish_id, "note": "Published."}


# ---------------------------------------------------------------------------
# adding a post to the plan
# ---------------------------------------------------------------------------

# Official per-account publishing limits through the APIs (rolling 24 h). Studio never plans past them.
PLATFORM_DAILY_CAP = {"instagram": 50, "facebook": 30, "tiktok": 15, "youtube": 100}
YOUTUBE_PROJECT_DAILY = 100       # uploads per day for one Google project, across ALL accounts
TIKTOK_UNAUDITED_USERS = 5        # accounts per 24 h that an unaudited TikTok app may post for


def _same_day(e: Dict[str, Any], day: str) -> bool:
    try:
        return _local_day(e.get("scheduled_time") or "") == day
    except ValueError:
        return False


def _overlap_share(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    shorter = max(0.1, min(a[1] - a[0], b[1] - b[0]))
    return inter / shorter


def find_duplicate_moment(source: Optional[Dict[str, Any]], platforms: List[str],
                          queue: Optional[List[Dict[str, Any]]] = None) -> Optional[Tuple[Dict[str, Any], str]]:
    """Another planned post (any account) showing the same moment of the same stream on one of these
    platforms. Platforms show identical content only once, so the second copy just loses reach."""
    if not source or not source.get("job") or source.get("start") is None or source.get("end") is None:
        return None
    me = (float(source["start"]), float(source["end"]))
    for e in queue if queue is not None else load_schedule_queue():
        src = e.get("source") or {}
        if not _is_active(e) or src.get("job") != source["job"] or src.get("start") is None:
            continue
        if _overlap_share(me, (float(src["start"]), float(src["end"]))) < 0.5:
            continue
        for p in platforms:
            slot = (e.get("platforms") or {}).get(p)
            if slot and slot.get("status") != FAILED:
                return e, p
    return None


def matching_accounts(streamer: str) -> List[str]:
    """Accounts whose streamer list matches this clip's streamer (case-insensitive)."""
    want = (streamer or "").strip().lower()
    if not want:
        return []
    out = []
    for aid, acc in load_accounts().items():
        for s_ in acc.get("streamers") or []:
            s_ = s_.strip().lower()
            if s_ and (s_ == want or s_ in want or want in s_):
                out.append(aid)
                break
    return out


def schedule_clip_to_account(account_id: str, clip_path: str, title: Optional[str] = None,
                             description: Optional[str] = None, tags: Optional[List[str]] = None,
                             target_time_iso: Optional[str] = None, mode: str = "plan",
                             meta: Optional[Dict[str, Any]] = None,
                             source: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Add one clip to an account's plan. In "auto" mode the API work then runs in the background.

    Rules: a clip goes to one account; the same moment is never planned twice on one platform
    (even from two renders/accounts); daily limits per account and per platform are respected."""
    acc = get_account(account_id)
    if not acc:
        raise ValueError(f"Account '{account_id}' not found.")
    if not os.path.isfile(clip_path):
        raise FileNotFoundError(f"Clip file not found: {clip_path}")
    if mode not in ("plan", "auto"):
        raise ValueError("mode must be 'plan' or 'auto'")

    enabled = [p for p in PLATFORMS if ((acc.get("platforms") or {}).get(p) or {}).get("enabled")]
    if not enabled:
        raise ValueError("Switch on at least one platform for this account first.")

    with _lock:
        prev = get_assigned_clip_account(clip_path)
        if prev and prev != account_id:
            name = (get_account(prev) or {}).get("name", prev)
            raise ValueError(f"This clip is already planned for '{name}'. Each clip goes to one account.")
        if prev == account_id:
            raise ValueError("This clip is already in this account's plan.")

        queue_now = load_schedule_queue()
        dup = find_duplicate_moment(source, enabled, queue_now)
        if dup:
            other, plat = dup
            raise ValueError(f"This moment is already planned for '{other.get('account_name')}' on {plat.title()}. "
                             "Posting the same moment twice on one platform only splits its reach.")

        if not target_time_iso:
            d, t = calculate_next_slot(account_id)
            target_time_iso = f"{d}T{t}:00"
        when = _aware(target_time_iso)
        day = when.date().isoformat()
        cap = int(acc.get("max_clips_per_day", 4))
        if get_daily_scheduled_count(account_id, day) >= cap:
            raise ValueError(f"'{acc.get('name')}' already has {cap} clips on {day}. Pick another day.")
        for p in enabled:
            used = sum(1 for e in queue_now if e.get("account_id") == account_id and _is_active(e) and _same_day(e, day)
                       and ((e.get("platforms") or {}).get(p) or {}).get("status") not in (None, FAILED))
            if used >= PLATFORM_DAILY_CAP[p]:
                raise ValueError(f"{p.title()} allows {PLATFORM_DAILY_CAP[p]} posts a day per account through its API; "
                                 f"'{acc.get('name')}' is full on {day}.")

        title = (title or "").strip() or os.path.splitext(os.path.basename(clip_path))[0]
        caps = build_captions(title, meta)
        if description:
            for p in caps.values():
                p["text"] = description
        conn = connection_state(account_id)
        auto_blocked: Dict[str, str] = {}
        if mode == "auto" and conn.get("youtube") and "youtube" in enabled:
            yt_today = sum(1 for e in queue_now if e.get("mode") == "auto" and _is_active(e) and _same_day(e, day)
                           and ((e.get("platforms") or {}).get("youtube") or {}).get("status") not in (None, PLANNED, POSTED, FAILED))
            if yt_today >= YOUTUBE_PROJECT_DAILY:
                auto_blocked["youtube"] = (f"Your Google project's {YOUTUBE_PROJECT_DAILY} uploads for {day} are used up "
                                           "(shared by all accounts). Post this one by hand or pick another day.")
        if mode == "auto" and conn.get("tiktok") and "tiktok" in enabled and acc.get("tiktok_mode", "direct") == "direct":
            from .social_auth import tiktok_audited
            if not tiktok_audited():
                users = {e.get("account_id") for e in queue_now if e.get("mode") == "auto" and _is_active(e)
                         and _same_day(e, day) and ((e.get("platforms") or {}).get("tiktok") or {}).get("status")
                         not in (None, PLANNED, POSTED, FAILED)}
                users.discard(account_id)
                if len(users) >= TIKTOK_UNAUDITED_USERS:
                    auto_blocked["tiktok"] = (f"Until TikTok audits your app, only {TIKTOK_UNAUDITED_USERS} accounts a day can "
                                              "post through it, and that is used up. Post by hand, or set this account to "
                                              "'Send to TikTok drafts'.")
        plats: Dict[str, Dict[str, Any]] = {}
        for p in enabled:
            slot = dict(caps[p])
            slot["link"] = PLATFORM_LINKS[p]
            if p in auto_blocked:
                slot["status"] = PLANNED
                slot["note"] = auto_blocked[p]
            elif mode == "auto" and conn.get(p):
                slot["status"] = UPLOADING if p in ("youtube", "facebook", "tiktok") else HELD
                slot["note"] = ("Uploading..." if slot["status"] == UPLOADING else
                                "Studio publishes this at the set time (Instagram cannot schedule). Keep Studio running.")
            else:
                slot["status"] = PLANNED
                slot["note"] = ("Not connected - post it by hand." if mode == "auto" else "Open the site, paste the caption, schedule it there.")
            plats[p] = slot
        entry = {
            "id": f"post_{uuid.uuid4().hex[:10]}",
            "account_id": account_id,
            "account_name": acc.get("name"),
            "clip_path": clip_path,
            "clip_name": os.path.basename(clip_path),
            "title": title,
            "tags": tags or [],
            "scheduled_time": when.isoformat(timespec="seconds"),
            "mode": mode,
            "source": {k: (source or {}).get(k) for k in ("job", "start", "end", "streamer")} if source else None,
            "platforms": plats,
            "created_at": _now().isoformat(timespec="seconds"),
        }
        queue = load_schedule_queue()
        queue.append(entry)
        save_schedule_queue(queue)

    if any(p["status"] == UPLOADING for p in plats.values()):
        threading.Thread(target=_run_uploads, args=(entry["id"],), daemon=True, name=f"upload-{entry['id']}").start()
    entry["status"] = entry_status(entry)
    return entry


def auto_plan(library: List[Dict[str, Any]], mode: str = "auto", only_kept: bool = True,
              limit: int = 200) -> Dict[str, Any]:
    """Plan every unplanned clip onto the account(s) made for its streamer.

    Each clip goes to the matching account that has the fewest posts coming up, at its next free
    time. Clips with no matching account, or that would break a rule, are listed as skipped."""
    planned, skipped = [], []
    for c in library[:limit]:
        if c.get("used") or (only_kept and not c.get("kept")):
            continue
        streamer = c.get("streamer") or ""
        accs = matching_accounts(streamer)
        if not accs:
            skipped.append({"clip": c.get("name"), "why": f"No account is set for streamer '{streamer or '?'}'."})
            continue
        upcoming = {a: sum(1 for e in load_schedule_queue() if e.get("account_id") == a and _is_active(e)) for a in accs}
        last_err = ""
        for aid in sorted(accs, key=lambda a: upcoming[a]):
            try:
                acc = get_account(aid) or {}
                use_mode = mode if any(connection_state(aid).values()) else "plan"
                e = schedule_clip_to_account(aid, c["full_path"], title=c.get("title") or None, mode=use_mode,
                                             meta=c.get("meta"), source=c.get("source"))
                planned.append({"clip": c.get("name"), "account": acc.get("name"), "time": e["scheduled_time"]})
                last_err = ""
                break
            except (ValueError, FileNotFoundError) as ex:
                last_err = str(ex)
        if last_err:
            skipped.append({"clip": c.get("name"), "why": last_err})
    return {"planned": planned, "skipped": skipped}


def _set_platform(post_id: str, platform: str, **fields: Any) -> None:
    with _lock:
        queue = load_schedule_queue()
        for e in queue:
            if e.get("id") == post_id and platform in (e.get("platforms") or {}):
                e["platforms"][platform].update(fields)
        save_schedule_queue(queue)


def _find(post_id: str) -> Optional[Dict[str, Any]]:
    return next((e for e in load_schedule_queue() if e.get("id") == post_id), None)


def _run_uploads(post_id: str) -> None:
    """Background: do the API uploads for one post and record the TRUE result of each platform."""
    e = _find(post_id)
    if not e:
        return
    path, when, aid = e["clip_path"], e["scheduled_time"], e["account_id"]
    for p, slot in list(e["platforms"].items()):
        if slot.get("status") != UPLOADING:
            continue
        try:
            if p == "youtube":
                r = upload_to_youtube(aid, path, slot["title"] or e["title"], slot["text"], e.get("tags"), when)
            elif p == "facebook":
                r = upload_to_facebook_reel(aid, path, slot["text"], when)
            else:
                r = upload_to_tiktok(aid, path, slot["text"])
            _set_platform(post_id, p, **r)
        except Exception as ex:  # noqa: BLE001 - shown to the user as-is
            logger.warning("%s upload failed for %s: %s", p, post_id, ex)
            _set_platform(post_id, p, status=FAILED, note=str(ex)[:300])


def publish_due_posts() -> int:
    """Called every minute while Studio runs: publish Instagram posts whose time has come."""
    done = 0
    now = _now()
    for e in load_schedule_queue():
        slot = (e.get("platforms") or {}).get("instagram")
        if not slot or slot.get("status") != HELD:
            continue
        try:
            if _aware(e["scheduled_time"]) > now:
                continue
        except ValueError:
            continue
        _set_platform(e["id"], "instagram", status=UPLOADING, note="Publishing...")
        try:
            r = upload_to_instagram_reel(e["account_id"], e["clip_path"], slot["text"])
            late = (now - _aware(e["scheduled_time"])).total_seconds() > 600
            if late:
                r["note"] = "Published late - Studio was closed at the set time."
            _set_platform(e["id"], "instagram", **r)
        except Exception as ex:  # noqa: BLE001
            _set_platform(e["id"], "instagram", status=FAILED, note=str(ex)[:300])
        done += 1
    return done


def start_due_loop(interval: int = 60) -> threading.Thread:
    def loop():
        n = 0
        while True:
            try:
                publish_due_posts()
            except Exception as ex:  # noqa: BLE001
                logger.warning("due-loop error: %s", ex)
            if n % 15 == 0:   # every ~15 min: renew TikTok logins that are about to run out
                try:
                    from .social_auth import refresh_all
                    refresh_all([a for a in load_accounts() if load_credentials(a, "tiktok").get("refresh_token")])
                except Exception as ex:  # noqa: BLE001
                    logger.warning("token refresh loop error: %s", ex)
            n += 1
            time.sleep(interval)
    t = threading.Thread(target=loop, daemon=True, name="publish-due-loop")
    t.start()
    return t


def mark_platform(post_id: str, platform: str, posted: bool = True) -> bool:
    """User ticks a platform as posted (Plan mode), or un-ticks it."""
    e = _find(post_id)
    if not e or platform not in (e.get("platforms") or {}):
        return False
    _set_platform(post_id, platform, status=POSTED if posted else PLANNED,
                  note="Posted." if posted else "Open the site, paste the caption, schedule it there.")
    return True


def retry_platform(post_id: str, platform: str) -> bool:
    """Try a failed platform again (AUTO) or turn it back into a manual to-do."""
    e = _find(post_id)
    if not e or platform not in (e.get("platforms") or {}) or e["platforms"][platform].get("status") != FAILED:
        return False
    if e.get("mode") == "auto" and connection_state(e["account_id"]).get(platform):
        if platform == "instagram":
            _set_platform(post_id, platform, status=HELD, note="Will publish at the set time.")
        else:
            _set_platform(post_id, platform, status=UPLOADING, note="Uploading...")
            threading.Thread(target=_run_uploads, args=(post_id,), daemon=True).start()
    else:
        _set_platform(post_id, platform, status=PLANNED, note="Post it by hand.")
    return True


def queue_view() -> List[Dict[str, Any]]:
    """Queue with the one-word status filled in, newest day first."""
    out = []
    for e in load_schedule_queue():
        e = dict(e)
        e["status"] = entry_status(e)
        out.append(e)
    out.sort(key=lambda x: x.get("scheduled_time") or "")
    return out
