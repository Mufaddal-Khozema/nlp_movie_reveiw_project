"""Browser, stealth, pacing, and raw snapshot helpers for scraping.

Provides:
* ``BlockedError`` when a target returns 403/429 or a bot/CAPTCHA challenge.
* ``DomainPacer`` for sequential per-domain jittered waits and backoff.
* ``BrowserSession`` wrapping Playwright persistent Chromium + stealth.
* ``curl_get`` / ``curl_post`` via ``curl_cffi`` with Chrome TLS impersonation.
* ``save_snapshot`` / ``load_snapshots`` for gzipped raw HTML/JSON archiving.
"""
from __future__ import annotations

import gzip
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from curl_cffi import requests as curl_requests
from playwright.sync_api import BrowserContext, Page, sync_playwright
from playwright_stealth import Stealth

from scraper.config import DATA_DIR, RAW_DIR

BROWSER_PROFILE_DIR = DATA_DIR / ".browser-profile"

BLOCK_PHRASES = (
    "confirm you are human",
    "verify you are human",
    "access denied",
    "attention required! | cloudflare",
    "just a moment...",
    "automated access",
    "bot or automated",
)


class BlockedError(RuntimeError):
    """Raised when a platform blocks, rate-limits, or challenges a request."""

    def __init__(self, message: str, status: int | None = None, url: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.url = url


def check_blocked(status: int | None, title: str = "", html: str = "", url: str = "") -> None:
    """Raise ``BlockedError`` if status/title/body indicates a block or challenge."""
    if status in (403, 429, 503):
        raise BlockedError(f"HTTP {status} from {url or 'target'}", status=status, url=url)
    if status == 202 and len(html) < 4000:
        raise BlockedError(f"AWS WAF 202 challenge from {url or 'target'}", status=status, url=url)
    low_title = (title or "").lower()
    low_head = (html[:4000] if html else "").lower()
    for phrase in BLOCK_PHRASES:
        if phrase in low_title or phrase in low_head:
            raise BlockedError(f"Challenge/block detected ({phrase!r}) at {url}", status=status, url=url)


@dataclass
class DomainPacer:
    """Sequential per-domain rate limiter with jitter and exponential backoff."""

    min_delay: float = 2.0
    max_delay: float = 4.5
    max_backoff: float = 300.0
    _last_request: dict[str, float] = field(default_factory=dict)

    def wait(self, url_or_domain: str) -> None:
        domain = urlparse(url_or_domain).netloc or url_or_domain
        now = time.monotonic()
        last = self._last_request.get(domain)
        if last is not None:
            target_gap = random.uniform(self.min_delay, self.max_delay)
            elapsed = now - last
            if elapsed < target_gap:
                time.sleep(target_gap - elapsed)
        self._last_request[domain] = time.monotonic()

    def backoff(self, attempt: int) -> float:
        delay = min(self.max_backoff, (2.0 ** attempt) * 5.0 + random.uniform(0.5, 2.5))
        time.sleep(delay)
        return delay


def sanitize_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())


def snapshot_dir(source: str, title_id: str) -> Path:
    return RAW_DIR / sanitize_id(source) / sanitize_id(title_id)


def save_snapshot(
    source: str,
    title_id: str,
    page_num: int,
    content: str | bytes,
    *,
    ext: str = "html",
) -> Path:
    """Write a gzipped raw snapshot under ``data/raw/{source}/{title_id}/``."""
    out_dir = snapshot_dir(source, title_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"page-{page_num:04d}.{ext}.gz"
    raw = content.encode("utf-8") if isinstance(content, str) else content
    with gzip.open(path, "wb") as fh:
        fh.write(raw)
    return path


def load_snapshots(source: str, title_id: str) -> list[Path]:
    """Return sorted snapshot paths for ``(source, title_id)``."""
    out_dir = snapshot_dir(source, title_id)
    if not out_dir.exists():
        return []
    return sorted(out_dir.glob("page-*.gz"))


def read_snapshot(path: Path) -> str:
    with gzip.open(path, "rb") as fh:
        return fh.read().decode("utf-8", errors="replace")


def human_scroll(page: Page, steps: int = 3) -> None:
    """Scroll down in small randomized increments to mimic a reader."""
    for _ in range(steps):
        dy = random.randint(250, 650)
        page.mouse.wheel(0, dy)
        time.sleep(random.uniform(0.25, 0.7))


def curl_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    pacer: DomainPacer | None = None,
    impersonate: str = "chrome",
    timeout: int = 30,
) -> curl_requests.Response:
    if pacer is not None:
        pacer.wait(url)
    resp = curl_requests.get(url, headers=headers, impersonate=impersonate, timeout=timeout)
    check_blocked(resp.status_code, html=resp.text, url=url)
    return resp


def curl_post(
    url: str,
    *,
    json_body: Any = None,
    headers: dict[str, str] | None = None,
    pacer: DomainPacer | None = None,
    impersonate: str = "chrome",
    timeout: int = 30,
) -> curl_requests.Response:
    if pacer is not None:
        pacer.wait(url)
    resp = curl_requests.post(url, json=json_body, headers=headers, impersonate=impersonate, timeout=timeout)
    check_blocked(resp.status_code, html=resp.text, url=url)
    return resp


class BrowserSession:
    """Playwright persistent Chromium session with stealth and pacing."""

    def __init__(
        self,
        *,
        profile_dir: Path = BROWSER_PROFILE_DIR,
        headless: bool = False,
        pacer: DomainPacer | None = None,
    ) -> None:
        self.profile_dir = profile_dir
        self.headless = headless
        self.pacer = pacer or DomainPacer()
        self._stealth_cm: Any = None
        self._pw: Any = None
        self.context: BrowserContext | None = None
        self.page: Page | None = None

    def __enter__(self) -> BrowserSession:
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._stealth_cm = Stealth().use_sync(sync_playwright())
        self._pw = self._stealth_cm.__enter__()
        self.context = self._pw.chromium.launch_persistent_context(
            str(self.profile_dir.resolve()),
            headless=self.headless,
            args=["--disable-blink-features=AutomationControlled"],
            viewport={"width": 1366, "height": 768},
            locale="en-US",
        )
        self.page = self.context.pages[0] if self.context.pages else self.context.new_page()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self.context is not None:
                self.context.close()
        finally:
            if self._stealth_cm is not None:
                self._stealth_cm.__exit__(exc_type, exc, tb)
            self.context = None
            self.page = None

    def goto(self, url: str, *, wait_until: str = "domcontentloaded", timeout: int = 60000) -> tuple[int | None, str]:
        """Navigate with pacing, wait out transient JS challenges, and return ``(status, html)``."""
        assert self.page is not None
        self.pacer.wait(url)
        resp = self.page.goto(url, wait_until=wait_until, timeout=timeout)
        status = resp.status if resp is not None else None
        # Give AWS WAF / JS challenge a brief window to auto-resolve in headed mode
        for _ in range(10):
            try:
                title = self.page.title()
            except Exception:
                time.sleep(1.5)
                continue
            if "confirm you are human" in title.lower() or "just a moment" in title.lower():
                time.sleep(2.5)
            else:
                break
        self.page.wait_for_load_state("domcontentloaded", timeout=30000)
        time.sleep(random.uniform(1.0, 1.8))
        html = ""
        for _ in range(3):
            try:
                html = self.page.content()
                break
            except Exception:
                time.sleep(1.5)
        check_blocked(status, title=self.page.title(), html=html, url=url)
        return status, html
