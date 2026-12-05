"""clipper/social_auth.py - "Connect" buttons for TikTok and Meta (Facebook + Instagram).

Each platform needs ONE developer app (made once by the user, free):
  * TikTok : client key + client secret (TikTok for Developers -> Login Kit + Content Posting API)
  * Meta   : app id + app secret        (Meta for Developers -> Facebook Login, Instagram API)
  * Google : the OAuth client file (handled in social.py, unchanged)

Studio then signs each account in through the platform's own login page (OAuth). The browser
comes back to Studio at  http://localhost:<port>/api/social/oauth/<platform>/callback  and the
tokens are saved in config/tokens/ (git-ignored). Nothing here asks for or stores a password.

Token lifetimes (official):
  * TikTok access token 24 h, refresh token 365 days  -> refreshed automatically
  * Meta long-lived user token 60 days                 -> the UI warns before it runs out;
    Page tokens made from it do not expire
"""
import json
import logging
import os
import secrets
import time
import urllib.parse
from typing import Any, Dict, List, Optional

logger = logging.getLogger("clipper.social_auth")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENS_DIR = os.path.join(ROOT_DIR, "config", "tokens")
APPS_FILE = os.path.join(TOKENS_DIR, "apps.json")

GRAPH = "https://graph.facebook.com/v21.0"
TIKTOK_AUTH = "https://www.tiktok.com/v2/auth/authorize/"
TIKTOK_TOKEN = "https://open.tiktokapis.com/v2/oauth/token/"
TIKTOK_SCOPES = "user.info.basic,video.publish,video.upload"
META_SCOPES = ",".join([
    "pages_show_list", "pages_read_engagement", "pages_manage_posts", "publish_video",
    "instagram_basic", "instagram_content_publish", "business_management",
])

# state -> (account_id, platform, created) for sign-ins in progress (10 min to finish)
_PENDING: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# developer apps (one per platform)
# ---------------------------------------------------------------------------

def _write_private(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def load_apps() -> Dict[str, Dict[str, Any]]:
    if not os.path.isfile(APPS_FILE):
        return {}
    try:
        with open(APPS_FILE, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def save_app(platform: str, data: Dict[str, Any]) -> None:
    """platform: 'tiktok' {client_key, client_secret, audited} or 'meta' {app_id, app_secret}."""
    if platform not in ("tiktok", "meta"):
        raise ValueError("Unknown app type")
    apps = load_apps()
    cur = apps.get(platform, {})
    for k, v in data.items():
        if v is None:
            continue
        if isinstance(v, str):
            v = v.strip()
            if not v:          # an empty box keeps the saved value (secrets are never sent back)
                continue
        cur[k] = v
    apps[platform] = cur
    _write_private(APPS_FILE, apps)


def apps_public() -> Dict[str, Any]:
    """What the UI may see: which apps are set up, never the secrets."""
    apps = load_apps()
    t, m = apps.get("tiktok", {}), apps.get("meta", {})
    return {
        "tiktok": {"ready": bool(t.get("client_key") and t.get("client_secret")),
                   "client_key": t.get("client_key", ""), "audited": bool(t.get("audited"))},
        "meta": {"ready": bool(m.get("app_id") and m.get("app_secret")), "app_id": m.get("app_id", "")},
    }


def tiktok_audited() -> bool:
    return bool(load_apps().get("tiktok", {}).get("audited"))


def redirect_uri(base_url: str, platform: str) -> str:
    return base_url.rstrip("/") + f"/api/social/oauth/{platform}/callback"


# ---------------------------------------------------------------------------
# sign-in links
# ---------------------------------------------------------------------------

def _new_state(account_id: str, platform: str, redirect: str) -> str:
    now = time.time()
    for k in [k for k, v in _PENDING.items() if now - v["created"] > 600]:
        _PENDING.pop(k, None)
    st = secrets.token_urlsafe(24)
    _PENDING[st] = {"account_id": account_id, "platform": platform, "redirect": redirect, "created": now}
    return st


def take_state(state: str, platform: str) -> Dict[str, Any]:
    p = _PENDING.pop(state or "", None)
    if not p or p["platform"] != platform or time.time() - p["created"] > 600:
        raise ValueError("This sign-in link is old or was not started from Studio. Press Connect again.")
    return p


def tiktok_login_url(account_id: str, base_url: str) -> str:
    app = load_apps().get("tiktok", {})
    if not (app.get("client_key") and app.get("client_secret")):
        raise ValueError("Add your TikTok app's client key and secret first (Publish -> Upload apps).")
    redirect = redirect_uri(base_url, "tiktok")
    q = {"client_key": app["client_key"], "scope": TIKTOK_SCOPES, "response_type": "code",
         "redirect_uri": redirect, "state": _new_state(account_id, "tiktok", redirect)}
    return TIKTOK_AUTH + "?" + urllib.parse.urlencode(q)


def meta_login_url(account_id: str, base_url: str) -> str:
    app = load_apps().get("meta", {})
    if not (app.get("app_id") and app.get("app_secret")):
        raise ValueError("Add your Meta app's ID and secret first (Publish -> Upload apps).")
    redirect = redirect_uri(base_url, "meta")
    q = {"client_id": app["app_id"], "redirect_uri": redirect, "scope": META_SCOPES,
         "response_type": "code", "state": _new_state(account_id, "meta", redirect)}
    return "https://www.facebook.com/v21.0/dialog/oauth?" + urllib.parse.urlencode(q)


# ---------------------------------------------------------------------------
# finishing the sign-in (the platform sends the browser back with ?code=...)
# ---------------------------------------------------------------------------

def _post_form(url: str, data: Dict[str, Any]) -> Dict[str, Any]:
    import requests
    r = requests.post(url, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
    try:
        return r.json()
    except ValueError:
        return {"error": f"HTTP {r.status_code}"}


def _get(url: str, params: Dict[str, Any]) -> Dict[str, Any]:
    import requests
    r = requests.get(url, params=params, timeout=30)
    try:
        return r.json()
    except ValueError:
        return {"error": f"HTTP {r.status_code}"}


def _tiktok_save(account_id: str, tok: Dict[str, Any], old: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from .social import save_credentials
    now = int(time.time())
    creds = dict(old or {})
    creds.update({
        "access_token": tok["access_token"],
        "refresh_token": tok.get("refresh_token") or creds.get("refresh_token", ""),
        "open_id": tok.get("open_id") or creds.get("open_id", ""),
        "expires_at": now + int(tok.get("expires_in") or 86400),
        "refresh_expires_at": now + int(tok.get("refresh_expires_in") or 0) if tok.get("refresh_expires_in")
        else creds.get("refresh_expires_at", now + 365 * 86400),
    })
    save_credentials(account_id, "tiktok", creds)
    return creds


def finish_tiktok(state: str, code: str) -> Dict[str, Any]:
    p = take_state(state, "tiktok")
    app = load_apps().get("tiktok", {})
    tok = _post_form(TIKTOK_TOKEN, {"client_key": app.get("client_key"), "client_secret": app.get("client_secret"),
                                    "code": code, "grant_type": "authorization_code", "redirect_uri": p["redirect"]})
    if not tok.get("access_token"):
        raise RuntimeError(f"TikTok did not give a token: {tok.get('error_description') or tok.get('error') or tok}")
    creds = _tiktok_save(p["account_id"], tok)
    # the account's display name, so you can see WHICH TikTok got connected
    try:
        import requests
        info = requests.get("https://open.tiktokapis.com/v2/user/info/?fields=display_name,username",
                            headers={"Authorization": f"Bearer {creds['access_token']}"}, timeout=20).json()
        u = (info.get("data") or {}).get("user") or {}
        name = u.get("username") or u.get("display_name")
        if name:
            from .social import save_credentials
            creds["name"] = "@" + name if u.get("username") else name
            save_credentials(p["account_id"], "tiktok", creds)
    except Exception:
        pass
    return {"account_id": p["account_id"], "platform": "tiktok", "name": creds.get("name", "")}


def refresh_tiktok(account_id: str, force: bool = False) -> bool:
    """Swap the refresh token for a new access token when the current one has under an hour left."""
    from .social import load_credentials
    c = load_credentials(account_id, "tiktok")
    if not c.get("refresh_token"):
        return False
    if not force and int(c.get("expires_at") or 0) - time.time() > 3600:
        return True
    app = load_apps().get("tiktok", {})
    tok = _post_form(TIKTOK_TOKEN, {"client_key": app.get("client_key"), "client_secret": app.get("client_secret"),
                                    "grant_type": "refresh_token", "refresh_token": c["refresh_token"]})
    if not tok.get("access_token"):
        logger.warning("TikTok refresh failed for %s: %s", account_id, tok)
        return False
    _tiktok_save(account_id, tok, c)
    return True


def meta_pages(user_token: str) -> List[Dict[str, Any]]:
    """Facebook Pages this login manages, each with its linked Instagram professional account."""
    out: List[Dict[str, Any]] = []
    data = _get(f"{GRAPH}/me/accounts", {"fields": "id,name,access_token,instagram_business_account{id,username}",
                                         "access_token": user_token, "limit": 100})
    if data.get("error"):
        raise RuntimeError(str((data.get("error") or {}).get("message") or data["error"]))
    for pg in data.get("data") or []:
        ig = pg.get("instagram_business_account") or {}
        out.append({"page_id": pg.get("id"), "page_name": pg.get("name"), "page_token": pg.get("access_token"),
                    "ig_user_id": ig.get("id"), "ig_username": ig.get("username")})
    return out


def finish_meta(state: str, code: str) -> Dict[str, Any]:
    p = take_state(state, "meta")
    app = load_apps().get("meta", {})
    short = _get(f"{GRAPH}/oauth/access_token", {"client_id": app.get("app_id"), "client_secret": app.get("app_secret"),
                                                 "redirect_uri": p["redirect"], "code": code})
    if not short.get("access_token"):
        raise RuntimeError(f"Meta did not give a token: {(short.get('error') or {}).get('message') or short}")
    long = _get(f"{GRAPH}/oauth/access_token", {"grant_type": "fb_exchange_token", "client_id": app.get("app_id"),
                                                "client_secret": app.get("app_secret"), "fb_exchange_token": short["access_token"]})
    user_token = long.get("access_token") or short["access_token"]
    expires_at = int(time.time()) + int(long.get("expires_in") or 60 * 86400)
    pages = meta_pages(user_token)
    from .social import save_credentials
    save_credentials(p["account_id"], "meta_login", {"user_token": user_token, "expires_at": expires_at,
                                                     "pages": json.dumps(pages)})
    # one Page (and its Instagram) is the usual case: connect it straight away
    if len(pages) == 1:
        choose_meta_page(p["account_id"], pages[0]["page_id"])
    return {"account_id": p["account_id"], "platform": "meta", "pages": [
        {"page_id": x["page_id"], "page_name": x["page_name"], "ig_username": x.get("ig_username")} for x in pages]}


def meta_login_pages(account_id: str) -> List[Dict[str, Any]]:
    from .social import load_credentials
    c = load_credentials(account_id, "meta_login")
    try:
        pages = json.loads(c.get("pages") or "[]")
    except ValueError:
        pages = []
    return [{"page_id": x["page_id"], "page_name": x["page_name"], "ig_username": x.get("ig_username")} for x in pages]


def choose_meta_page(account_id: str, page_id: str) -> Dict[str, Any]:
    """Use this Facebook Page (and the Instagram account linked to it) for the Studio account."""
    from .social import load_credentials, save_credentials
    c = load_credentials(account_id, "meta_login")
    try:
        pages = json.loads(c.get("pages") or "[]")
    except ValueError:
        pages = []
    pg = next((x for x in pages if x.get("page_id") == page_id), None)
    if not pg:
        raise ValueError("That Page is not in this Meta login. Connect again.")
    exp = c.get("expires_at", "")
    save_credentials(account_id, "facebook", {"access_token": pg["page_token"], "page_id": pg["page_id"],
                                              "name": pg.get("page_name", ""), "via": "oauth"})
    if pg.get("ig_user_id"):
        save_credentials(account_id, "instagram", {"access_token": c.get("user_token"), "ig_user_id": pg["ig_user_id"],
                                                   "name": "@" + pg["ig_username"] if pg.get("ig_username") else "",
                                                   "expires_at": exp, "via": "oauth"})
    return {"facebook": pg.get("page_name"), "instagram": pg.get("ig_username")}


# ---------------------------------------------------------------------------
# keep logins alive
# ---------------------------------------------------------------------------

def refresh_all(account_ids: List[str]) -> None:
    """Called from the minute loop: renew TikTok tokens that are about to run out."""
    for aid in account_ids:
        try:
            refresh_tiktok(aid)
        except Exception as e:  # noqa: BLE001
            logger.warning("token refresh failed for %s: %s", aid, e)
