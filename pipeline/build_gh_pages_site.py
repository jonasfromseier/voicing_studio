#!/usr/bin/env python3
"""
Builds the full-quality static HTTP-streaming GitHub Pages site in
/home/antigravity/voicing-studio/ with:
  - Native 720p (1280x720) & 480p (626x480) H.264 +faststart MP4s
  - 480x270 whole-neck Hand PiP MP4s (+faststart)
  - 44.1 kHz 128 kbps MP3 stems (Mix / Guitar / BS-RoFormer Violin)
  - data/recordings.js + index.html + .nojekyll + .github/workflows/pages.yml + README.md
"""

import json
import subprocess
from pathlib import Path

from build_standalone_artifact import (
    build_audio_only_timeline,
    build_timeline_profile,
    pack_transcription_data,
    shift_timestamps,
)

ROOT = Path("/home/antigravity")
SITE = ROOT / "voicing-studio"
MEDIA = SITE / "media"
DATA = SITE / "data"
GH_WF = SITE / ".github/workflows"
TEMPLATE_PATH = ROOT / "pipeline/standalone_template.html"


def transcode_video(src: Path, dst: Path, start_s: float, dur_s: float | None, crf: int, fps: int) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start_s > 0:
        cmd += ["-ss", str(start_s)]
    if dur_s is not None:
        cmd += ["-t", str(dur_s)]
    cmd += [
        "-i", str(src),
        "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-g", str(fps), "-keyint_min", str(fps), "-sc_threshold", "0", "-bf", "0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def encode_mp3(src_wav: Path, dst_mp3: Path, start_s: float, dur_s: float | None, bitrate: str = "128k") -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start_s > 0:
        cmd += ["-ss", str(start_s)]
    if dur_s is not None:
        cmd += ["-t", str(dur_s)]
    cmd += [
        "-i", str(src_wav),
        "-ar", "44100", "-ac", "2", "-b:a", bitrate,
        str(dst_mp3),
    ]
    subprocess.run(cmd, check=True)


TOM_PIP_KEYFRAMES = [
    [9.5,  [0.56, 0.44, 0.96, 0.74]],
    [28.5, [0.58, 0.44, 0.96, 0.74]],
    [42.8, [0.04, 0.24, 0.96, 0.78]],
    [44.8, [0.04, 0.24, 0.96, 0.78]],
    [46.0, [0.14, 0.40, 0.98, 0.86]],
    [47.2, [0.34, 0.46, 0.98, 0.84]],
    [49.2, [0.58, 0.44, 0.96, 0.74]],
    [57.5, [0.58, 0.44, 0.96, 0.74]],
]

MARGARET1_PIP_KEYFRAMES = [
    [53.0,  [0.30, 0.34, 0.84, 0.78]],
    [59.0,  [0.30, 0.34, 0.84, 0.78]],
    [61.5,  [0.24, 0.36, 0.99, 0.90]],
    [87.5,  [0.24, 0.36, 0.99, 0.90]],
    [129.5, [0.30, 0.38, 0.90, 0.84]],
    [149.0, [0.30, 0.38, 0.90, 0.84]],
    [151.0, [0.32, 0.44, 0.99, 0.94]],
    [161.0, [0.32, 0.44, 0.99, 0.94]],
    [163.0, [0.26, 0.38, 0.78, 0.80]],
    [170.0, [0.26, 0.38, 0.78, 0.80]],
]

MARGARET2_PIP_KEYFRAMES = [
    [49.5, [0.30, 0.36, 0.99, 0.88]],
    [56.0, [0.26, 0.36, 0.99, 0.88]],
    [64.5, [0.12, 0.34, 0.99, 0.88]],
    [66.0, [0.00, 0.28, 1.00, 0.86]],
    [73.5, [0.00, 0.28, 1.00, 0.86]],
    [85.5, [0.24, 0.44, 0.99, 0.96]],
    [90.0, [0.36, 0.44, 0.96, 0.88]],
]


def main() -> None:
    SITE.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    GH_WF.mkdir(parents=True, exist_ok=True)

    # Remove obsolete separate *_pip.mp4 files (PiP is now rendered directly from full-res video at 0ms drift)
    for old_pip in MEDIA.glob("*_pip.mp4"):
        old_pip.unlink()

    # --- 1. Tom Anderson — Auld Resting Chair (720p BBC, 108.0..165.5s = 57.5s, 30fps, 1s GOP) ---
    print("[gh-pages] Encoding Tom Anderson (1280x720 1s-GOP + 128k MP3 stems)...", flush=True)
    v2_root = ROOT / "video2"
    v2_off, v2_dur = 108.0, 57.5
    transcode_video(v2_root / "media/segment.mp4", MEDIA / "tom_video.mp4", v2_off, v2_dur, crf=22, fps=30)
    encode_mp3(v2_root / "media/segment.wav", MEDIA / "tom_mix.mp3", v2_off, v2_dur)
    encode_mp3(v2_root / "media/stems/guitar_isolated.wav", MEDIA / "tom_guitar.mp3", v2_off, v2_dur)

    v2_data = json.loads((v2_root / "data/transcription.json").read_text())
    v2_data["summary"] = {
        "total_bars": len(v2_data["bars"]),
        "verified_bars": sum(1 for b in v2_data["bars"] if b.get("status") == "verified"),
    }
    shift_timestamps(v2_data, v2_off, 0.0)
    v2_tl = build_timeline_profile(v2_root / "media/stems/guitar_isolated.wav", v2_root / "data/pip_timeline.json", v2_off, v2_dur, num_bins=160)
    v2_pack = pack_transcription_data(v2_data, v2_tl["windows"])

    # --- 2. Margaret & Willie — Set 1 (05:25, 626x480, 11.0..195.5s = 184.5s, 25fps, 1s GOP) ---
    print("[gh-pages] Encoding Margaret & Willie Set 1 (626x480 1s-GOP + 128k MP3 stems)...", flush=True)
    v1_off, v1_dur = 11.0, 184.5
    transcode_video(ROOT / "media/segment.mp4", MEDIA / "margaret1_video.mp4", v1_off, v1_dur, crf=22, fps=25)
    if (MEDIA / "margaret1_video.mp4").stat().st_size > 25 * 1024 * 1024:
        print("  Re-encoding margaret1_video.mp4 at CRF 24 to stay well under 25 MB...", flush=True)
        transcode_video(ROOT / "media/segment.mp4", MEDIA / "margaret1_video.mp4", v1_off, v1_dur, crf=24, fps=25)
    encode_mp3(ROOT / "media/segment.wav", MEDIA / "margaret1_mix.mp3", v1_off, v1_dur)
    encode_mp3(ROOT / "media/stems/guitar_isolated.wav", MEDIA / "margaret1_guitar.mp3", v1_off, v1_dur)

    v1_data = json.loads((ROOT / "data/transcription.json").read_text())
    v1_data["summary"] = {
        "total_bars": len(v1_data["bars"]),
        "verified_bars": sum(1 for b in v1_data["bars"] if b.get("status") == "verified"),
    }
    shift_timestamps(v1_data, v1_off, 314.0)
    v1_tl = build_timeline_profile(ROOT / "media/stems/guitar_isolated.wav", ROOT / "data/pip_timeline.json", v1_off, v1_dur, num_bins=200)
    v1_pack = pack_transcription_data(v1_data, v1_tl["windows"])

    # --- 3. Margaret & Willie — Set 2 (20:42, 626x480, 119.0s, 25fps, 1s GOP + BS-RoFormer 3-Stem) ---
    print("[gh-pages] Encoding Margaret & Willie Set 2 (626x480 1s-GOP + 3x 128k MP3 stems)...", flush=True)
    m2_root = ROOT / "margaret2"
    m2_dur = 119.0
    transcode_video(m2_root / "media/segment.mp4", MEDIA / "margaret2_video.mp4", 0.0, m2_dur, crf=22, fps=25)
    encode_mp3(m2_root / "media/segment.wav", MEDIA / "margaret2_mix.mp3", 0.0, m2_dur)
    encode_mp3(m2_root / "media/stems/guitar_isolated.wav", MEDIA / "margaret2_guitar.mp3", 0.0, m2_dur)
    encode_mp3(m2_root / "media/stems/violin_other.wav", MEDIA / "margaret2_violin.mp3", 0.0, m2_dur)

    m2_data = json.loads((m2_root / "data/transcription.json").read_text())
    m2_data["summary"] = {
        "total_bars": len(m2_data["bars"]),
        "verified_bars": sum(1 for b in m2_data["bars"] if b.get("status") == "verified"),
    }
    shift_timestamps(m2_data, 0.0, 1241.5)
    m2_tl = build_timeline_profile(m2_root / "media/stems/guitar_isolated.wav", m2_root / "data/pip_timeline.json", 0.0, m2_dur, num_bins=190)
    m2_pack = pack_transcription_data(m2_data, m2_tl["windows"])

    # --- 4. Django Reinhardt & Stéphane Grappelli — Alabamy Bound (Audio-Only · BS-RoFormer 3-Stem) ---
    print("[gh-pages] Encoding Django Reinhardt (3x 128k MP3 stems)...", flush=True)
    a4_root = ROOT / "audio4"
    encode_mp3(a4_root / "media/segment.wav", MEDIA / "django_mix.mp3", 0.0, None)
    encode_mp3(a4_root / "media/stems/guitar_isolated.wav", MEDIA / "django_guitar.mp3", 0.0, None)
    encode_mp3(a4_root / "media/stems/violin_other.wav", MEDIA / "django_violin.mp3", 0.0, None)

    a4_raw = json.loads((a4_root / "data/transcription.json").read_text())
    a4_bars = a4_raw["bars"]
    for b in a4_bars:
        b["section"] = "Alabamy Bound (G Maj)"
    a4_data = {"source_range": {"start_sec": 0.0}, "summary": {"total_bars": len(a4_bars), "verified_bars": 0}, "bars": a4_bars}
    a4_tl = build_audio_only_timeline(a4_root / "media/stems/guitar_isolated.wav", a4_bars, num_bins=200)
    a4_pack = pack_transcription_data(a4_data, [])

    def stats(d, tl):
        ver = d["summary"].get("verified_bars", 0)
        runs = sum(1 for b in d["bars"] if b.get("event_type") == "bass_run")
        cov = round(sum(1 for v in tl["vis"] if v > 0) / tl["bins"] * 100)
        return ver, runs, cov

    v2_ver, v2_runs, v2_cov = stats(v2_data, v2_tl)
    v1_ver, v1_runs, v1_cov = stats(v1_data, v1_tl)
    m2_ver, m2_runs, m2_cov = stats(m2_data, m2_tl)
    a4_hi = sum(1 for b in a4_bars if b.get("agree"))
    a4_runs = sum(1 for b in a4_bars if b.get("event_type") == "bass_run")

    recordings = [
        {
            "id": "tom_anderson_auld_resting_chair",
            "shortTag": "Tom 720p",
            "label": f"1. Tom Anderson — Auld Resting Chair, 720p BBC ({len(v2_data['bars'])} 1/8ths · {v2_cov}% PiP)",
            "subtitle": f"Tom Anderson & Peerie Willie (720p BBC · D Maj) · {v2_ver} Verified · {v2_runs} Runs",
            "data": v2_pack,
            "video": "media/tom_video.mp4",
            "pipKeyframes": TOM_PIP_KEYFRAMES,
            "audio": {"mix": "media/tom_mix.mp3", "guitar": "media/tom_guitar.mp3"},
            "timeline": v2_tl,
        },
        {
            "id": "margaret_robertson_msr",
            "shortTag": "Set 1 (05:25)",
            "label": f"2. Margaret & Willie — Set 1 (05:25, A/Bb Maj, {len(v1_data['bars'])} 1/8ths · {v1_cov}% PiP)",
            "subtitle": f"Peerie Willie & Margaret Robertson (1999 Set 1 · A/Bb Maj) · {v1_ver} Verified · {v1_runs} Runs",
            "data": v1_pack,
            "video": "media/margaret1_video.mp4",
            "pipKeyframes": MARGARET1_PIP_KEYFRAMES,
            "audio": {"mix": "media/margaret1_mix.mp3", "guitar": "media/margaret1_guitar.mp3"},
            "timeline": v1_tl,
        },
        {
            "id": "margaret_robertson_set2",
            "shortTag": "Set 2 (20:42)",
            "label": f"3. Margaret & Willie — Set 2 (20:42, A Maj / F#m, {len(m2_data['bars'])} 1/8ths · BS-RoFormer 3-Stem)",
            "subtitle": f"Peerie Willie & Margaret Robertson (1999 Set 2 · A Maj / F#m · BS-RoFormer) · {m2_ver} Verified · {m2_runs} Runs",
            "data": m2_pack,
            "video": "media/margaret2_video.mp4",
            "pipKeyframes": MARGARET2_PIP_KEYFRAMES,
            "audio": {
                "mix": "media/margaret2_mix.mp3",
                "guitar": "media/margaret2_guitar.mp3",
                "violin": "media/margaret2_violin.mp3",
            },
            "timeline": m2_tl,
        },
        {
            "id": "django_reinhardt_alabamy_bound",
            "shortTag": "Django",
            "audioOnly": True,
            "label": f"4. Django Reinhardt — Alabamy Bound (Audio-Only · {a4_hi} High-Conf · {a4_runs} Runs)",
            "subtitle": "Django Reinhardt & Stéphane Grappelli (Audio-Only · BS-RoFormer 3-Stem · 136 BPM)",
            "data": a4_pack,
            "audio": {
                "mix": "media/django_mix.mp3",
                "guitar": "media/django_guitar.mp3",
                "violin": "media/django_violin.mp3",
            },
            "timeline": a4_tl,
        },
    ]

    (DATA / "recordings.js").write_text(
        "window.__PW_RECORDINGS__ = " + json.dumps(recordings, separators=(",", ":")) + ";"
    )

    tpl = TEMPLATE_PATH.read_text()
    target_script = "<script>\n    /*__EMBEDDED_MULTI_BUNDLE__*/\n  </script>"
    assert target_script in tpl, "Expected script block not found in standalone_template.html"
    index_html = tpl.replace(target_script, '<script src="data/recordings.js"></script>', 1)
    assert "data/recordings.js" in index_html and "__EMBEDDED_MULTI_BUNDLE__" not in index_html
    (SITE / "index.html").write_text(index_html)

    (SITE / ".nojekyll").write_text("")
    (SITE / ".gitignore").write_text(".DS_Store\n__pycache__/\n*.tmp.*\n")
    (GH_WF / "pages.yml").write_text("""name: Deploy Voicing Studio to GitHub Pages

on:
  push:
    branches: ["main"]
  workflow_dispatch:

permissions:
  contents: read
  pages: write
  id-token: write

concurrency:
  group: "pages"
  cancel-in-progress: false

jobs:
  deploy:
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    runs-on: ubuntu-latest
    steps:
      - name: Checkout
        uses: actions/checkout@v4
      - name: Configure Pages
        uses: actions/configure-pages@v5
      - name: Upload static artifact
        uses: actions/upload-pages-artifact@v3
        with:
          path: "."
      - name: Deploy to GitHub Pages
        id: deployment
        uses: actions/deploy-pages@v4
""")

    (SITE / "README.md").write_text("""# Voicing Studio — Peerie Willie Johnson & Django Reinhardt

Interactive Soundslice-style guitar voicing study player with full-quality `+faststart` streaming video, whole-neck Hand PiP, separated audio stems, and an editable chord/TAB timeline.

## Recordings Included
1. **Tom Anderson & Peerie Willie Johnson — *The Auld Resting Chair*** (720p BBC, `01:48–02:45`, D Major, whole-neck PiP)
2. **Peerie Willie Johnson & Margaret Robertson — *Set 1 (05:25)*** (`March, Strathspey & Reel`, A/Bb Major, whole-neck PiP)
3. **Peerie Willie Johnson & Margaret Robertson — *Set 2 (20:42)*** (`A Major / F#m`, BS-RoFormer Dedicated Violin 3-stem separation + whole-neck PiP)
4. **Django Reinhardt & Stéphane Grappelli — *Alabamy Bound*** (Audio-only, BS-RoFormer Dedicated Violin 3-stem separation)

## Deploying to GitHub Pages
1. Push this repository to GitHub (`main` branch).
2. Open **Settings → Pages** and set **Source** to **GitHub Actions**.
3. The workflow in `.github/workflows/pages.yml` automatically publishes `index.html`, `data/recordings.js`, and all streaming `media/` files.
""")

    total_bytes = 0
    print("\n=== Site File Inventory ===")
    for p in sorted(SITE.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            total_bytes += sz
            assert sz < 45 * 1024 * 1024, f"File exceeds 45 MB limit: {p} ({sz} bytes)"
            print(f"  {sz / 1024 / 1024:6.2f} MB  {p.relative_to(SITE)}")
    print(f"\n[gh-pages] Built static streaming site at {SITE}: {total_bytes / 1024 / 1024:.2f} MB total")


if __name__ == "__main__":
    main()
