"""Cached, polite HTTP with retries. Cache key = sha1(url)."""
import hashlib, json, time
from pathlib import Path
import requests
from .config import RAW, USER_AGENT

_S = requests.Session()
_S.headers["User-Agent"] = USER_AGENT


def _path(url: str, sub: str, ext: str) -> Path:
    d = RAW / sub
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha1(url.encode()).hexdigest()[:20] + ext)


def get(url, sub="misc", ext=".bin", ttl=None, retries=4, timeout=30, allow_404=False, delay=0.0, miss_ttl=None):
    """Return bytes (or None for 403/404 when allow_404). ttl=None -> cache forever."""
    p = _path(url, sub, ext)
    miss = p.with_suffix(p.suffix + ".miss")
    if p.exists() and (ttl is None or time.time() - p.stat().st_mtime < ttl):
        return p.read_bytes()
    if allow_404 and miss.exists() and (miss_ttl is None or time.time() - miss.stat().st_mtime < miss_ttl):
        return None
    err = None
    for i in range(retries):
        try:
            r = _S.get(url, timeout=timeout)
            if r.status_code in (403, 404) and allow_404:
                miss.touch()
                return None
            r.raise_for_status()
            p.write_bytes(r.content)
            if delay:
                time.sleep(delay)
            return r.content
        except requests.RequestException as e:  # retry with backoff
            err = e
            time.sleep(2 ** i)
    raise RuntimeError(f"GET failed {url}: {err}")


def get_json(url, sub="json", ttl=None, **kw):
    b = get(url, sub=sub, ext=".json", ttl=ttl, **kw)
    return None if b is None else json.loads(b)
