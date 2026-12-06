#!/usr/bin/env python3
"""
Utility: Generate visual contact sheets of detected close-up fretboard crops
and sampled full frames so we can visually inspect neck position, thumb-over bass,
capo placement, and camera cuts.
"""

import json
import math
from pathlib import Path
from PIL import Image, ImageDraw


def make_grid(image_entries: list[tuple[Path, str]], out_path: Path, cols: int = 5, thumb_w: int = 260, thumb_h: int = 175) -> None:
    if not image_entries:
        return
    rows = math.ceil(len(image_entries) / cols)
    pad = 8
    header_h = 22
    cell_w = thumb_w + pad
    cell_h = thumb_h + header_h + pad
    canvas = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (28, 24, 20))
    draw = ImageDraw.Draw(canvas)

    for idx, (img_path, label) in enumerate(image_entries):
        r = idx // cols
        c = idx % cols
        x = pad + c * cell_w
        y = pad + r * cell_h
        try:
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((thumb_w, thumb_h))
            ox = x + (thumb_w - im.width) // 2
            oy = y + header_h + (thumb_h - im.height) // 2
            canvas.paste(im, (ox, oy))
        except Exception:
            pass
        draw.text((x + 4, y + 3), label[:38], fill=(242, 232, 214))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=88)
    print(f"[sheets] Saved {out_path} ({len(image_entries)} tiles)")


def main() -> None:
    root = Path(".").resolve()
    fa_path = root / "data" / "frame_analysis.json"
    if not fa_path.exists():
        raise FileNotFoundError("Missing data/frame_analysis.json")
    fa = json.loads(fa_path.read_text())
    frames = fa.get("frames", [])

    # 1. Sampled full-frame overview every 10 frames (every 5 seconds)
    overview = [
        (root / f["frame_path"], f"t={f['clip_time']:05.1f}s {f['visibility_status'][:10]}")
        for f in frames[::10]
    ]
    make_grid(overview[:25], root / "data" / "sheet_overview_1.jpg", cols=5)
    if len(overview) > 25:
        make_grid(overview[25:50], root / "data" / "sheet_overview_2.jpg", cols=5)

    # 2. Clear close-up crops (sorted by clip_time, sampled up to 50)
    clear = [f for f in frames if f["visibility_status"] == "clear_closeup" and f.get("crop_path")]
    step = max(1, len(clear) // 40)
    clear_entries = [
        (
            root / f["crop_path"],
            f"t={f['clip_time']:05.1f}s sh={f['sharpness']:.0f} T={int(bool((f.get('geometry') or {}).get('thumb_over_neck')))}",
        )
        for f in clear[::step]
    ]
    make_grid(clear_entries[:25], root / "data" / "sheet_crops_1.jpg", cols=5)
    if len(clear_entries) > 25:
        make_grid(clear_entries[25:50], root / "data" / "sheet_crops_2.jpg", cols=5)


if __name__ == "__main__":
    main()
