"""Cloud LLM Cascade Engine for CLIP AUTO.

Orchestrates multi-provider cloud fallback:
  Tier 1: Groq Cloud (Blazing-fast ~0.8s, GPT-OSS 120B / Qwen 27B)
  Tier 2: NVIDIA NIM (Nemotron 3.5 / MiniMax M3.1 Flash)
  Tier 3: Google Gemini (Gemini Flash Lite / Gemini Flash Latest)
  Tier 4: Local Ollama (RTX GPU fallback when offline or all rate-limited)

Includes per-provider RPM/TPM pre-send rate limiting from config, Retry-After
honouring, and automatic concurrency drop to workers=1 once a 429 arrives.
"""
import os
import re
import json
import time
import logging
import threading
from collections import deque
from typing import Optional, Dict, Any, List, Tuple
import requests

try:
    from dotenv import load_dotenv
    # Load .env from project root
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.isfile(env_path):
        load_dotenv(env_path)
except Exception:
    pass

logger = logging.getLogger("clipper.llm_cascade")

# Telemetry tracking
_last_active_provider: str = "ollama"
_last_latency_s: float = 0.0
_provider_fail_counts: Dict[str, int] = {}
_tls = threading.local()

DEFAULT_RATE_LIMITS: Dict[str, Dict[str, int]] = {
    "groq": {"rpm": 20, "tpm": 7500},
    "gemini": {"rpm": 10, "tpm": 100000},
    "nvidia": {"rpm": 20, "tpm": 40000},
    "ollama": {"rpm": 60, "tpm": 200000},
}


def _load_provider_limits(provider: str) -> Tuple[int, int]:
    """Read (rpm, tpm) for `provider` from config/clipper.yaml with safe defaults."""
    d = DEFAULT_RATE_LIMITS.get(provider, {"rpm": 20, "tpm": 50000})
    rpm, tpm = int(d["rpm"]), int(d["tpm"])
    try:
        from .config import load_config
        cfg = (load_config() or {}).get("llm", {}) or {}
        rl = (cfg.get("rate_limits", {}) or {}).get(provider, {}) or {}
        if rl.get("rpm") is not None:
            rpm = max(1, int(rl["rpm"]))
        if rl.get("tpm") is not None:
            tpm = max(500, int(rl["tpm"]))
    except Exception:
        pass
    return rpm, tpm


def _parse_retry_after(resp: Any) -> Optional[float]:
    """Parse HTTP Retry-After or rate-limit reset headers in seconds."""
    if resp is None or not hasattr(resp, "headers"):
        return None
    val = (
        resp.headers.get("Retry-After")
        or resp.headers.get("retry-after")
        or resp.headers.get("x-ratelimit-reset-tokens")
        or resp.headers.get("x-ratelimit-reset-requests")
    )
    if not val:
        return None
    s = str(val).strip()
    try:
        return max(0.0, float(s))
    except ValueError:
        pass
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?", s.lower())
    if m and any(m.groups()):
        mins = float(m.group(1) or 0.0)
        secs = float(m.group(2) or 0.0)
        ms = float(m.group(3) or 0.0)
        return max(0.0, mins * 60.0 + secs + ms / 1000.0)
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(s)
        return max(0.0, dt.timestamp() - time.time())
    except Exception:
        return None


class _ProviderBucket:
    def __init__(self, initial_workers: int = 2):
        self.cond = threading.Condition()
        self.events: deque = deque()  # deque of [id, monotonic_ts, tokens]
        self.active: int = 0
        self.max_workers: int = initial_workers
        self.hit_429: bool = False
        self.cooldown_until: float = 0.0
        self._next_id: int = 1


class ProviderRateLimiter:
    """Sliding-window (60s) RPM + TPM + Retry-After + 429 concurrency limiter."""

    def __init__(self, window_s: float = 60.0):
        self.window_s = window_s
        self._lock = threading.Lock()
        self._buckets: Dict[str, _ProviderBucket] = {}

    def _bucket(self, provider: str) -> _ProviderBucket:
        with self._lock:
            b = self._buckets.get(provider)
            if b is None:
                b = _ProviderBucket(initial_workers=1 if provider == "ollama" else 2)
                self._buckets[provider] = b
            return b

    def _prune(self, b: _ProviderBucket, now: float) -> None:
        cutoff = now - self.window_s
        while b.events and b.events[0][1] <= cutoff:
            b.events.popleft()

    def _needed_wait_locked(self, b: _ProviderBucket, provider: str, est_tokens: int, now: float) -> float:
        self._prune(b, now)
        rpm, tpm = _load_provider_limits(provider)
        wait_s = max(0.0, b.cooldown_until - now)

        if b.active >= b.max_workers:
            wait_s = max(wait_s, 0.5)

        if len(b.events) >= rpm and b.events:
            idx = len(b.events) - rpm
            expire_t = b.events[idx][1] + self.window_s + 0.05
            wait_s = max(wait_s, expire_t - now)

        cur_tokens = sum(ev[2] for ev in b.events)
        if b.events and (cur_tokens + est_tokens > tpm):
            # Find earliest time enough oldest events expire for est_tokens to fit (or window empties)
            running = cur_tokens
            for ev in b.events:
                running -= ev[2]
                if running + est_tokens <= tpm or running == 0:
                    expire_t = ev[1] + self.window_s + 0.05
                    wait_s = max(wait_s, expire_t - now)
                    break

        return max(0.0, wait_s)

    def wait_needed(self, provider: str, est_tokens: int = 2000) -> float:
        b = self._bucket(provider)
        with b.cond:
            return self._needed_wait_locked(b, provider, est_tokens, time.monotonic())

    def acquire(self, provider: str, est_tokens: int = 2000, max_wait_s: float = 90.0) -> Optional[int]:
        """Wait until RPM, TPM, Retry-After cooldown, and concurrency allow sending."""
        b = self._bucket(provider)
        deadline = time.monotonic() + max(0.0, max_wait_s)
        with b.cond:
            while True:
                now = time.monotonic()
                self._prune(b, now)
                rpm, tpm = _load_provider_limits(provider)
                cur_tokens = sum(ev[2] for ev in b.events)

                cooldown_ok = now >= b.cooldown_until
                workers_ok = b.active < b.max_workers
                rpm_ok = len(b.events) < rpm
                tpm_ok = (len(b.events) == 0) or (cur_tokens + est_tokens <= tpm)

                if cooldown_ok and workers_ok and rpm_ok and tpm_ok:
                    ev_id = b._next_id
                    b._next_id += 1
                    b.active += 1
                    b.events.append([ev_id, now, est_tokens])
                    return ev_id

                remaining = deadline - now
                if remaining <= 0:
                    return None

                wait_s = self._needed_wait_locked(b, provider, est_tokens, now)
                wait_s = min(max(0.05, wait_s), remaining)
                b.cond.wait(timeout=wait_s)

    def release(self, provider: str, ev_id: Optional[int], actual_tokens: Optional[int] = None) -> None:
        if ev_id is None:
            return
        b = self._bucket(provider)
        with b.cond:
            b.active = max(0, b.active - 1)
            if actual_tokens is not None and actual_tokens > 0:
                for ev in b.events:
                    if ev[0] == ev_id:
                        ev[2] = int(actual_tokens)
                        break
            b.cond.notify_all()

    def record_429(self, provider: str, retry_after_s: Optional[float] = None) -> None:
        """Drop provider concurrency to workers=1 and apply Retry-After cooldown."""
        b = self._bucket(provider)
        cooldown = 15.0 if retry_after_s is None else max(0.5, float(retry_after_s))
        with b.cond:
            b.hit_429 = True
            b.max_workers = 1
            b.cooldown_until = max(b.cooldown_until, time.monotonic() + cooldown)
            b.cond.notify_all()

    def any_429(self, provider: Optional[str] = None) -> bool:
        if provider is not None:
            return self._bucket(provider).hit_429
        with self._lock:
            return any(b.hit_429 for b in self._buckets.values())

    def snapshot(self, provider: str) -> Dict[str, Any]:
        b = self._bucket(provider)
        with b.cond:
            return {
                "max_workers": b.max_workers,
                "hit_429": b.hit_429,
                "active": b.active,
                "cooldown_remaining_s": round(max(0.0, b.cooldown_until - time.monotonic()), 2),
                "window_requests": len(b.events),
                "window_tokens": sum(ev[2] for ev in b.events),
            }


_RATE_LIMITER = ProviderRateLimiter()


def get_rate_limiter() -> ProviderRateLimiter:
    return _RATE_LIMITER


def reset_rate_limiter() -> None:
    global _RATE_LIMITER
    _RATE_LIMITER = ProviderRateLimiter()


def _reset_tls_meta():
    _tls.meta = {
        "provider": None,
        "latency_s": 0.0,
        "retries": [],
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def get_last_call_meta() -> Dict[str, Any]:
    """Return telemetry dict for the most recent call_llm_cascade on the current thread."""
    return dict(getattr(_tls, "meta", {}) or {})


def _get_api_key(name: str) -> str:
    """Retrieve API key from env or config."""
    key = os.environ.get(name, "").strip()
    if key:
        return key
    # Fallback check in config/clipper.yaml or user_overrides
    try:
        from .config import load_config
        cfg = load_config().get("llm", {})
        return str(cfg.get("keys", {}).get(name.lower(), "")).strip()
    except Exception:
        return ""


def clean_json_response(raw_text: str) -> str:
    """Extract clean JSON substring from response."""
    if not raw_text:
        return ""
    text = raw_text.strip()

    # Check for markdown code blocks anywhere in text
    code_block = re.search(r"```(?:json)?\s*([\{\[].*?[\}\]])\s*```", text, re.DOTALL | re.IGNORECASE)
    if code_block:
        return code_block.group(1).strip()

    # Find the last valid JSON object or array (avoids quoted prompt examples)
    matches = list(re.finditer(r"(\{[\s\S]*\}|\[[\s\S]*\])", text))
    if matches:
        for m in reversed(matches):
            candidate = m.group(1).strip()
            try:
                json.loads(candidate)
                return candidate
            except Exception:
                pass
        return matches[-1].group(1).strip()

    return text.strip()


def _record_meta(provider: str, usage: Dict[str, Any], latency_s: float) -> None:
    meta = getattr(_tls, "meta", None)
    if meta is None:
        _reset_tls_meta()
        meta = _tls.meta
    meta["provider"] = provider
    meta["latency_s"] = round(latency_s, 2)
    meta["prompt_tokens"] = int(usage.get("prompt_tokens", 0) or 0)
    meta["completion_tokens"] = int(usage.get("completion_tokens", 0) or 0)
    meta["total_tokens"] = int(usage.get("total_tokens", meta["prompt_tokens"] + meta["completion_tokens"]) or 0)


def _record_retry(event: str) -> None:
    meta = getattr(_tls, "meta", None)
    if meta is None:
        _reset_tls_meta()
        meta = _tls.meta
    meta["retries"].append(event)


def _estimate_tokens(prompt: str, system_prompt: Optional[str]) -> int:
    chars = len(prompt or "") + len(system_prompt or "")
    return max(400, chars // 3 + 1000)


def call_groq(
    prompt: str,
    system_prompt: Optional[str] = None,
    timeout: float = 25.0,
    max_wait_s: float = 65.0,
) -> Optional[str]:
    """Tier 1: Blazing fast Groq Cloud inference."""
    api_key = _get_api_key("GROQ_API_KEY")
    if not api_key:
        return None

    models = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
    sys_content = system_prompt or "You are a world-class viral video judge and hook writer for TikTok, YouTube Shorts, and Reels. Output strict, valid JSON only."
    est_tokens = _estimate_tokens(prompt, sys_content)

    for model in models:
        handle = _RATE_LIMITER.acquire("groq", est_tokens=est_tokens, max_wait_s=max_wait_s)
        if handle is None:
            _record_retry(f"groq:{model} limiter_timeout")
            return None
        actual_tokens = None
        try:
            t0 = time.time()
            req_body = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_content},
                    {"role": "user", "content": prompt}
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.2,
                "max_tokens": 2500
            }
            if "gpt-oss" in model:
                req_body["reasoning_effort"] = "low"
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "CLIP_AUTO/2.0"
                },
                json=req_body,
                timeout=timeout
            )
            if resp.status_code == 200:
                res_data = resp.json()
                usage = res_data.get("usage", {}) or {}
                actual_tokens = int(usage.get("total_tokens", 0) or 0) or None
                content = res_data.get("choices", [{}])[0].get("message", {}).get("content", "")
                if content:
                    lat = time.time() - t0
                    _record_meta(f"groq:{model}", usage, lat)
                    logger.info(f"Groq ({model}) answered in {lat:.2f}s")
                    return clean_json_response(content)
            elif resp.status_code in (429, 503):
                ra = _parse_retry_after(resp)
                _RATE_LIMITER.record_429("groq", ra)
                ra_msg = f" (Retry-After={ra:.1f}s)" if ra is not None else ""
                _record_retry(f"groq:{model} HTTP {resp.status_code}{ra_msg}")
                logger.warning(f"Groq ({model}) busy/rate-limited (HTTP {resp.status_code}){ra_msg}. Cascading...")
                return None
            else:
                _record_retry(f"groq:{model} HTTP {resp.status_code}")
                logger.debug(f"Groq ({model}) returned {resp.status_code}: {resp.text[:100]}")
        except Exception as e:
            _record_retry(f"groq:{model} exc: {type(e).__name__}")
            logger.debug(f"Groq ({model}) exception: {e}")
        finally:
            _RATE_LIMITER.release("groq", handle, actual_tokens=actual_tokens)
    return None


def call_nvidia(
    prompt: str,
    system_prompt: Optional[str] = None,
    timeout: float = 4.0,
    max_wait_s: float = 15.0,
) -> Optional[str]:
    """Tier 2: NVIDIA NIM (Nemotron 3.5 & High-IQ Cloud Reasoning)."""
    api_key = _get_api_key("NVIDIA_API_KEY")
    if not api_key or _provider_fail_counts.get("nvidia", 0) >= 2:
        return None

    models = ["nvidia/nemotron-3.5-lightning-30b-a3b"]
    sys_content = system_prompt or "You are a master viral video editor and content strategist. Output strict, valid JSON only."
    est_tokens = _estimate_tokens(prompt, sys_content)

    for model in models:
        handle = _RATE_LIMITER.acquire("nvidia", est_tokens=est_tokens, max_wait_s=max_wait_s)
        if handle is None:
            return None
        actual_tokens = None
        try:
            t0 = time.time()
            resp = requests.post(
                "https://integrate.api.nvidia.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "CLIP_AUTO/2.0"
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": sys_content},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.2,
                    "max_tokens": 4096
                },
                timeout=timeout
            )
            if resp.status_code == 200:
                res_data = resp.json()
                usage = res_data.get("usage", {}) or {}
                actual_tokens = int(usage.get("total_tokens", 0) or 0) or None
                msg = res_data.get("choices", [{}])[0].get("message", {})
                content = msg.get("content")
                if not content and msg.get("reasoning_content"):
                    cleaned = clean_json_response(msg.get("reasoning_content"))
                    if cleaned and (cleaned.startswith("{") or cleaned.startswith("[")):
                        content = cleaned
                if content:
                    lat = time.time() - t0
                    _record_meta(f"nvidia:{model}", usage, lat)
                    logger.info(f"NVIDIA ({model}) answered in {lat:.2f}s")
                    return clean_json_response(content)
            elif resp.status_code in (429, 503):
                ra = _parse_retry_after(resp)
                _RATE_LIMITER.record_429("nvidia", ra)
                _provider_fail_counts["nvidia"] = _provider_fail_counts.get("nvidia", 0) + 1
                _record_retry(f"nvidia:{model} HTTP {resp.status_code}")
                logger.warning(f"NVIDIA ({model}) rate-limited (HTTP {resp.status_code}). Cascading to next...")
            else:
                _provider_fail_counts["nvidia"] = _provider_fail_counts.get("nvidia", 0) + 1
                _record_retry(f"nvidia:{model} HTTP {resp.status_code}")
                logger.debug(f"NVIDIA ({model}) returned {resp.status_code}: {resp.text[:100]}")
        except Exception as e:
            _provider_fail_counts["nvidia"] = _provider_fail_counts.get("nvidia", 0) + 1
            _record_retry(f"nvidia:{model} exc: {type(e).__name__}")
            logger.debug(f"NVIDIA ({model}) exception: {e}")
        finally:
            _RATE_LIMITER.release("nvidia", handle, actual_tokens=actual_tokens)
    return None


def call_gemini(
    prompt: str,
    system_prompt: Optional[str] = None,
    timeout: float = 20.0,
    max_wait_s: float = 65.0,
) -> Optional[str]:
    """Tier 3: Google Gemini (Deep Context & Slang Understanding)."""
    api_key = _get_api_key("GEMINI_API_KEY")
    if not api_key:
        return None

    models = ["gemini-flash-lite-latest", "gemini-flash-latest"]
    full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
    est_tokens = _estimate_tokens(prompt, system_prompt)

    for model in models:
        handle = _RATE_LIMITER.acquire("gemini", est_tokens=est_tokens, max_wait_s=max_wait_s)
        if handle is None:
            _record_retry(f"gemini:{model} limiter_timeout")
            return None
        actual_tokens = None
        try:
            t0 = time.time()
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            resp = requests.post(
                url,
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": full_prompt}]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "temperature": 0.2,
                        "maxOutputTokens": 4096
                    }
                },
                timeout=timeout
            )
            if resp.status_code == 200:
                res_json = resp.json()
                parts = res_json.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                if parts and "text" in parts[0]:
                    lat = time.time() - t0
                    um = res_json.get("usageMetadata", {}) or {}
                    actual_tokens = int(um.get("totalTokenCount", 0) or 0) or None
                    _record_meta(
                        f"gemini:{model}",
                        {
                            "prompt_tokens": um.get("promptTokenCount", 0),
                            "completion_tokens": um.get("candidatesTokenCount", 0),
                            "total_tokens": um.get("totalTokenCount", 0),
                        },
                        lat,
                    )
                    logger.info(f"Gemini ({model}) answered in {lat:.2f}s")
                    return clean_json_response(parts[0]["text"])
            elif resp.status_code in (429, 503):
                ra = _parse_retry_after(resp)
                _RATE_LIMITER.record_429("gemini", ra)
                ra_msg = f" (Retry-After={ra:.1f}s)" if ra is not None else ""
                _record_retry(f"gemini:{model} HTTP {resp.status_code}{ra_msg}")
                logger.warning(f"Gemini ({model}) busy/quota (HTTP {resp.status_code}){ra_msg}. Cascading...")
                if resp.status_code == 429:
                    return None
            else:
                _record_retry(f"gemini:{model} HTTP {resp.status_code}")
                logger.debug(f"Gemini ({model}) returned {resp.status_code}: {resp.text[:100]}")
        except Exception as e:
            _record_retry(f"gemini:{model} exc: {type(e).__name__}")
            logger.debug(f"Gemini ({model}) exception: {e}")
        finally:
            _RATE_LIMITER.release("gemini", handle, actual_tokens=actual_tokens)
    return None


def call_local_ollama(
    prompt: str,
    endpoint: str = "http://localhost:11434",
    model: str = "qwen3:14b",
    timeout: float = 120.0
) -> Optional[str]:
    """Tier 4: Offline Local Ollama on RTX GPU."""
    handle = _RATE_LIMITER.acquire("ollama", est_tokens=_estimate_tokens(prompt, None), max_wait_s=timeout)
    if handle is None:
        return None
    actual_tokens = None
    try:
        t0 = time.time()
        url = f"{endpoint.rstrip('/')}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "think": False,
            "keep_alive": -1,
            "options": {"temperature": 0.2, "num_ctx": 8192}
        }
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code == 200:
            res_json = resp.json()
            lat = time.time() - t0
            ptok = int(res_json.get("prompt_eval_count", 0) or 0)
            ctok = int(res_json.get("eval_count", 0) or 0)
            actual_tokens = (ptok + ctok) or None
            _record_meta(
                f"ollama:{model}",
                {"prompt_tokens": ptok, "completion_tokens": ctok},
                lat,
            )
            logger.info(f"Local Ollama ({model}) answered in {lat:.2f}s")
            return clean_json_response(res_json.get("response", ""))
        else:
            _record_retry(f"ollama:{model} HTTP {resp.status_code}")
            logger.warning(f"Local Ollama ({model}) returned HTTP {resp.status_code}: {resp.text[:150]}")
    except Exception as e:
        _record_retry(f"ollama:{model} exc: {type(e).__name__}")
        logger.warning(f"Local Ollama inference failed: {e}")
    finally:
        _RATE_LIMITER.release("ollama", handle, actual_tokens=actual_tokens)
    return None


def call_llm_cascade(
    prompt: str,
    system_prompt: Optional[str] = None,
    endpoint: str = "http://localhost:11434",
    local_model: str = "qwen3:14b",
    timeout: float = 120.0,
    preferred_model: Optional[str] = None,
) -> Optional[str]:
    """Execute LLM call across cascading tiers until a high-quality answer is obtained.

    Pass 1 prefers any provider that can send within <= 2.0s (no cooldown/limit block).
    Pass 2 waits cleanly for the limiter/Retry-After window before giving up.
    """
    global _last_active_provider, _last_latency_s
    _reset_tls_meta()

    pref = preferred_model
    if not pref:
        try:
            from .config import load_config
            pref = load_config().get("llm", {}).get("model", "")
        except Exception:
            pref = ""
    pref_str = str(pref or "").strip().lower()
    est_tokens = _estimate_tokens(prompt, system_prompt)

    def run_groq(max_wait: float):
        if _get_api_key("GROQ_API_KEY"):
            t0 = time.time()
            res = call_groq(prompt, system_prompt=system_prompt, timeout=25.0, max_wait_s=max_wait)
            if res:
                return res, "groq (gpt-oss-120b)", round(time.time() - t0, 2)
        return None, None, 0.0

    def run_nvidia(max_wait: float):
        if _get_api_key("NVIDIA_API_KEY"):
            t0 = time.time()
            res = call_nvidia(prompt, system_prompt=system_prompt, timeout=6.0, max_wait_s=min(max_wait, 15.0))
            if res:
                return res, "nvidia (nemotron)", round(time.time() - t0, 2)
        return None, None, 0.0

    def run_gemini(max_wait: float):
        if _get_api_key("GEMINI_API_KEY"):
            t0 = time.time()
            res = call_gemini(prompt, system_prompt=system_prompt, timeout=20.0, max_wait_s=max_wait)
            if res:
                return res, "gemini (flash)", round(time.time() - t0, 2)
        return None, None, 0.0

    def run_ollama(max_wait: float):
        t0 = time.time()
        res = call_local_ollama(prompt, endpoint=endpoint, model=local_model, timeout=timeout)
        if res:
            return res, f"ollama ({local_model})", round(time.time() - t0, 2)
        return None, None, 0.0

    runners = {
        "groq": run_groq,
        "nvidia": run_nvidia,
        "gemini": run_gemini,
        "ollama": run_ollama,
    }

    if "nvidia" in pref_str or "nemotron" in pref_str:
        order = ["nvidia", "groq", "gemini", "ollama"]
    elif "groq" in pref_str:
        order = ["groq", "nvidia", "gemini", "ollama"]
    elif "gemini" in pref_str:
        order = ["gemini", "groq", "nvidia", "ollama"]
    elif pref_str and not any(k in pref_str for k in ("auto", "cascade", "default")):
        order = ["ollama", "groq", "gemini", "nvidia"]
    else:
        order = ["groq", "gemini", "nvidia", "ollama"]

    # Pass 1: try tiers that are immediately ready (wait <= 2s)
    deferred: List[str] = []
    for pkey in order:
        if pkey != "ollama" and _RATE_LIMITER.wait_needed(pkey, est_tokens) > 2.0:
            deferred.append(pkey)
            continue
        res, prov_name, latency = runners[pkey](2.0)
        if res:
            _last_active_provider = prov_name
            _last_latency_s = latency
            return res

    # Pass 2: wait cleanly for deferred cloud tiers' RPM/TPM / Retry-After windows
    for pkey in deferred:
        res, prov_name, latency = runners[pkey](65.0)
        if res:
            _last_active_provider = prov_name
            _last_latency_s = latency
            return res

    logger.error("All LLM tiers in cascade failed or rate-limited.")
    return None


def get_llm_status(preferred_model: Optional[str] = None) -> Dict[str, Any]:
    """Return diagnostic status of all configured providers, reflecting user preference."""
    try:
        from .config import load_config
        pref = preferred_model or load_config().get("llm", {}).get("model", "")
    except Exception:
        pref = preferred_model or ""

    pref_lower = str(pref or "").lower()
    if "nvidia" in pref_lower or "nemotron" in pref_lower:
        active_display = "nvidia (nemotron)"
    elif "groq" in pref_lower:
        active_display = "groq (qwen 27b)"
    elif "gemini" in pref_lower:
        active_display = "gemini (flash)"
    elif pref and not any(k in pref_lower for k in ("auto", "cascade")):
        active_display = f"ollama ({pref})"
    else:
        active_display = _last_active_provider or "auto cascade"

    return {
        "selected_model": pref,
        "active_provider": active_display,
        "last_active_provider": _last_active_provider,
        "last_latency_s": _last_latency_s,
        "providers_configured": {
            "groq": bool(_get_api_key("GROQ_API_KEY")),
            "nvidia": bool(_get_api_key("NVIDIA_API_KEY")),
            "gemini": bool(_get_api_key("GEMINI_API_KEY")),
            "ollama": True
        }
    }
