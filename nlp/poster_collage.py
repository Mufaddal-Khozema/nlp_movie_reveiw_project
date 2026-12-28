"""Generate a 32x13 poster collage PNG for the reviewed films and TV series in data/reviews.db.

Episodes (``imdb_type`` tvEpisode/podcastEpisode or a non-empty
``parent_series_id``) are excluded, so each tile is an actual title rather than
an episode of a show.

Outputs (count in filenames is the number of titles included):
- data/exports/poster_collage_<n>.png (3200x1950)
- data/exports/poster_collage_<n>_dark.png (3200x1950, 0.35x brightness for slide backgrounds)
"""
from __future__ import annotations

import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

COLS, ROWS = 32, 13
W, H = 100, 150
CACHE_DIR = Path("data/raw/posters")
OUT_DIR = Path("data/exports")

PALETTE = [
    (225, 29, 116),
    (224, 138, 0),
    (13, 148, 136),
    (124, 58, 237),
    (37, 99, 235),
    (234, 88, 12),
]


def _initials(title: str) -> str:
    words = [w for w in title.split() if w and w[0].isalnum()]
    if not words:
        return "?"
    if len(words) == 1:
        return words[0][:2].upper()
    return (words[0][0] + words[1][0]).upper()


def _fallback_tile(tid: str, title: str) -> Image.Image:
    h = int(hashlib.md5(tid.encode("utf-8")).hexdigest()[:8], 16)
    r, g, b = PALETTE[h % len(PALETTE)]
    tile = Image.new("RGB", (W, H), (max(18, r // 3), max(16, g // 3), max(24, b // 3)))
    draw = ImageDraw.Draw(tile)
    draw.rectangle([4, 4, W - 5, H - 5], outline=(r, g, b), width=2)
    txt = _initials(title)
    draw.text((W // 2 - 8, H // 2 - 6), txt, fill=(241, 238, 247))
    return tile


def _fetch_poster(tid: str, title: str, url: str | None) -> Image.Image:
    if not url:
        return _fallback_tile(tid, title)
    cache_file = CACHE_DIR / f"{tid.replace(':', '_')}.jpg"
    if cache_file.exists():
        try:
            with Image.open(cache_file) as im:
                return ImageOps.fit(im.convert("RGB"), (W, H), method=Image.Resampling.LANCZOS)
        except Exception:
            pass
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        resp.raise_for_status()
        im = Image.open(BytesIO(resp.content)).convert("RGB")
        cache_file.write_bytes(resp.content)
        return ImageOps.fit(im, (W, H), method=Image.Resampling.LANCZOS)
    except Exception:
        return _fallback_tile(tid, title)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect("data/reviews.db")
    rows = conn.execute("""
        SELECT r.title_id, t.title, t.poster_url, COUNT(*) AS c
        FROM reviews r
        JOIN titles t ON t.id = r.title_id
        WHERE COALESCE(t.imdb_type, '') NOT IN ('tvEpisode', 'podcastEpisode')
          AND COALESCE(t.parent_series_id, '') = ''
        GROUP BY r.title_id, t.title, t.poster_url
        ORDER BY c DESC
    """).fetchall()
    conn.close()

    rows = rows[: COLS * ROWS]
    total = len(rows)
    out_path = OUT_DIR / f"poster_collage_{total}.png"
    out_dark_path = OUT_DIR / f"poster_collage_{total}_dark.png"
    print(f"Building {COLS}x{ROWS} poster collage for {total} titles (episodes excluded)...")

    tiles: dict[int, Image.Image] = {}
    ok_count = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {
            pool.submit(_fetch_poster, tid, title, url): (idx, url)
            for idx, (tid, title, url, _) in enumerate(rows)
        }
        for fut in as_completed(futs):
            idx, url = futs[fut]
            tile = fut.result()
            tiles[idx] = tile
            if url:
                ok_count += 1

    canvas = Image.new("RGB", (COLS * W, ROWS * H), (23, 20, 29))
    for idx in range(len(rows)):
        r, c = divmod(idx, COLS)
        canvas.paste(tiles[idx], (c * W, r * H))

    canvas.save(out_path, optimize=True)
    dark = ImageEnhance.Brightness(canvas).enhance(0.35)
    dark.save(out_dark_path, optimize=True)
    print(f"Saved {out_path} ({canvas.size[0]}x{canvas.size[1]}) and {out_dark_path}")


if __name__ == "__main__":
    main()
