#!/usr/bin/env python3
"""
End-to-end local pipeline runner for transcribing Peerie Willie Johnson's guitar voicings
from the March, Strathspey & Reel set (https://youtu.be/oMvqwl6N-s8, 05:14–09:27).

Runs Steps 1 -> 2 -> 3 -> 4 and outputs data/transcription.json + data/transcription_data.js
ready for index.html.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n==================== {label} ====================", flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise SystemExit(f"Pipeline stopped at {label} (exit code {res.returncode}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Peerie Willie Johnson guitar transcription pipeline.")
    parser.add_argument("--url", default="https://youtu.be/oMvqwl6N-s8", help="YouTube URL")
    parser.add_argument("--local-video", default=None, help="Path to local video file (skips yt-dlp)")
    parser.add_argument("--local-audio", default=None, help="Optional separate local audio file to mux with --local-video")
    parser.add_argument("--local-already-trimmed", action="store_true", help="Local video is already the 05:14-09:27 clip")
    parser.add_argument("--cookies-from-browser", default=None, help="Browser for yt-dlp cookies (chrome, firefox, safari)")
    parser.add_argument("--cookies", default=None, help="Path to cookies.txt for yt-dlp")
    parser.add_argument("--start", default="00:05:14", help="Segment start HH:MM:SS")
    parser.add_argument("--end", default="00:09:27", help="Segment end HH:MM:SS")
    parser.add_argument("--fps", type=float, default=2.0, help="Frame extraction rate")
    parser.add_argument("--skip-demucs", action="store_true", help="Skip Demucs guitar/fiddle separation")
    parser.add_argument("--sections-json", default=None, help="Optional JSON defining March/Strathspey/Reel timestamps")
    parser.add_argument("--force", action="store_true", help="Force re-running all stages")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    py = sys.executable

    step1 = [
        py, str(root / "pipeline" / "01_extract_media.py"),
        "--url", args.url,
        "--start", args.start,
        "--end", args.end,
        "--fps", str(args.fps),
        "--out-dir", str(root),
    ]
    if args.local_video:
        step1 += ["--local-video", args.local_video]
    if args.local_audio:
        step1 += ["--local-audio", args.local_audio]
    if args.local_already_trimmed:
        step1 += ["--local-already-trimmed"]
    if args.cookies_from_browser:
        step1 += ["--cookies-from-browser", args.cookies_from_browser]
    if args.cookies:
        step1 += ["--cookies", args.cookies]
    if args.force:
        step1 += ["--force"]

    step2 = [py, str(root / "pipeline" / "02_audio_analysis.py"), "--root", str(root)]
    if args.skip_demucs:
        step2 += ["--skip-demucs"]
    if args.sections_json:
        step2 += ["--sections-json", args.sections_json]
    if args.force:
        step2 += ["--force-demucs"]

    step3 = [py, str(root / "pipeline" / "03_closeup_crop.py"), "--root", str(root)]
    if args.force:
        step3 += ["--force"]

    step4 = [py, str(root / "pipeline" / "04_voicing_mapper.py"), "--root", str(root)]

    run_step(step1, "STEP 1: Media Extraction (yt-dlp + ffmpeg)")
    run_step(step2, "STEP 2: Beat, Bass Pitch & Chroma Analysis (Demucs + librosa)")
    run_step(step3, "STEP 3: Close-Up Fretboard Cropping (OpenCV + MediaPipe)")
    run_step(step4, "STEP 4: Zero-Hallucination Voicing Mapping")

    print("\nPipeline complete! Open index.html (or run: python3 -m http.server 8000) to review & export.")


if __name__ == "__main__":
    main()
