#!/usr/bin/env python3
"""
Step 1: Media Extraction
Downloads the specified segment (05:14–09:27) from YouTube using yt-dlp and ffmpeg,
exports the audio as WAV (44.1 kHz stereo + mono), and extracts video frames at 2 fps
into ./frames/.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

VIDEO_URL = "https://youtu.be/oMvqwl6N-s8"
DEFAULT_START = "00:05:14"
DEFAULT_END = "00:09:27"
DEFAULT_START_SEC = 5 * 60 + 14   # 314.0
DEFAULT_END_SEC = 9 * 60 + 27     # 567.0


def run(cmd: list[str], desc: str) -> subprocess.CompletedProcess:
    print(f"[step1] {desc}: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.returncode != 0:
        print(f"[step1] ERROR ({desc}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}", file=sys.stderr)
        raise RuntimeError(f"Command failed: {desc}")
    return res


def parse_hms(hms: str) -> float:
    parts = [float(p) for p in hms.split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract video segment, WAV audio, and 2 fps frames.")
    parser.add_argument("--url", default=VIDEO_URL, help="YouTube video URL")
    parser.add_argument("--local-video", default=None, help="Path to an already-downloaded local video file (skips yt-dlp)")
    parser.add_argument("--local-audio", default=None, help="Optional separate local audio file to mux with --local-video")
    parser.add_argument("--local-already-trimmed", action="store_true", help="Treat --local-video/--local-audio as already trimmed to the target segment")
    parser.add_argument("--cookies-from-browser", default=None, help="Browser name for yt-dlp --cookies-from-browser (e.g. chrome, firefox, safari)")
    parser.add_argument("--cookies", default=None, help="Path to Netscape cookies.txt for yt-dlp")
    parser.add_argument("--start", default=DEFAULT_START, help="Start timestamp (HH:MM:SS)")
    parser.add_argument("--end", default=DEFAULT_END, help="End timestamp (HH:MM:SS)")
    parser.add_argument("--fps", type=float, default=2.0, help="Frame extraction rate (default: 2.0)")
    parser.add_argument("--out-dir", default=".", help="Workspace root directory")
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract even if files exist")
    args = parser.parse_args()

    root = Path(args.out_dir).resolve()
    media_dir = root / "media"
    frames_dir = root / "frames"
    data_dir = root / "data"
    media_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    start_sec = parse_hms(args.start)
    end_sec = parse_hms(args.end)
    duration_sec = end_sec - start_sec

    segment_mp4 = media_dir / "segment.mp4"
    audio_wav = media_dir / "segment.wav"
    audio_mp3 = media_dir / "segment.mp3"
    meta_json = data_dir / "media_meta.json"

    video_title = "Peerie Willie Johnson and Margaret Robertson"
    video_id = "oMvqwl6N-s8"
    uploader = "Graham Dolan"

    if args.local_video:
        local_src = Path(args.local_video).expanduser().resolve()
        if not local_src.exists():
            raise FileNotFoundError(f"Local video not found: {local_src}")
        local_aud = Path(args.local_audio).expanduser().resolve() if args.local_audio else None
        if local_aud and not local_aud.exists():
            raise FileNotFoundError(f"Local audio not found: {local_aud}")
        print(f"[step1] Using local video input: {local_src}" + (f" + audio: {local_aud}" if local_aud else ""), flush=True)
        if args.force or not segment_mp4.exists():
            if args.local_already_trimmed and not local_aud:
                if local_src != segment_mp4:
                    shutil.copy2(local_src, segment_mp4)
            elif local_aud:
                trim_args = [] if args.local_already_trimmed else ["-ss", str(start_sec), "-t", str(duration_sec)]
                run(
                    [
                        "ffmpeg", "-y",
                        *trim_args, "-i", str(local_src),
                        *trim_args, "-i", str(local_aud),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                        "-c:a", "aac", "-b:a", "192k",
                        "-shortest",
                        str(segment_mp4),
                    ],
                    f"Muxing & slicing local video + audio ({args.start}-{args.end})",
                )
            else:
                run(
                    [
                        "ffmpeg", "-y",
                        "-ss", str(start_sec),
                        "-t", str(duration_sec),
                        "-i", str(local_src),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                        "-c:a", "aac", "-b:a", "192k",
                        str(segment_mp4),
                    ],
                    f"Slicing local video {args.start}-{args.end} with ffmpeg",
                )
    else:
        yt_dlp_base = ["yt-dlp", "--no-playlist"]
        if shutil.which("node"):
            yt_dlp_base += ["--js-runtimes", "node", "--remote-components", "ejs:github"]
        if args.cookies_from_browser:
            yt_dlp_base += ["--cookies-from-browser", args.cookies_from_browser]
        if args.cookies:
            yt_dlp_base += ["--cookies", str(Path(args.cookies).expanduser().resolve())]

        # 1. Fetch metadata from yt-dlp
        info_res = run(
            [*yt_dlp_base, "--dump-single-json", args.url],
            "Fetching YouTube metadata",
        )
        info = json.loads(info_res.stdout)
        video_title = info.get("title", video_title)
        video_id = info.get("id", video_id)
        uploader = info.get("uploader", uploader)
        print(f"[step1] Video: {video_title} ({video_id}) by {uploader}")

        # 2. Download segment with yt-dlp --download-sections (best mp4 video+audio)
        if args.force or not segment_mp4.exists():
            if segment_mp4.exists():
                segment_mp4.unlink()
            section_spec = f"*{args.start}-{args.end}"
            dl_cmd = [
                *yt_dlp_base,
                "--download-sections", section_spec,
                "--force-keyframes-at-cuts",
                "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "--merge-output-format", "mp4",
                "-o", str(segment_mp4),
                args.url,
            ]
            try:
                run(dl_cmd, f"Downloading segment {section_spec}")
            except RuntimeError:
                # Fallback: download full best mp4 and slice accurately with ffmpeg
                print("[step1] Falling back to full download + ffmpeg slice...", flush=True)
                full_mp4 = media_dir / "full_source.mp4"
                if not full_mp4.exists():
                    run(
                        [
                            *yt_dlp_base,
                            "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                            "--merge-output-format", "mp4",
                            "-o", str(full_mp4),
                            args.url,
                        ],
                        "Downloading full source video",
                    )
                run(
                    [
                        "ffmpeg", "-y",
                        "-ss", str(start_sec),
                        "-t", str(duration_sec),
                        "-i", str(full_mp4),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                        "-c:a", "aac", "-b:a", "192k",
                        str(segment_mp4),
                    ],
                    "Slicing segment with ffmpeg",
                )

    # 3. Export WAV (44.1 kHz, 16-bit PCM stereo) for librosa / demucs
    if args.force or not audio_wav.exists():
        run(
            [
                "ffmpeg", "-y",
                "-i", str(segment_mp4),
                "-vn",
                "-acodec", "pcm_s16le",
                "-ar", "44100",
                "-ac", "2",
                str(audio_wav),
            ],
            "Exporting WAV audio",
        )

    # Also export a compact MP3/M4A for lightweight web playback in index.html
    if args.force or not audio_mp3.exists():
        run(
            [
                "ffmpeg", "-y",
                "-i", str(audio_wav),
                "-c:a", "libmp3lame",
                "-b:a", "192k",
                str(audio_mp3),
            ],
            "Exporting MP3 audio for web visualizer",
        )

    # 4. Extract frames at 2 fps into ./frames/
    existing_frames = sorted(frames_dir.glob("frame_*.jpg"))
    if args.force or not existing_frames:
        for old in existing_frames:
            old.unlink()
        run(
            [
                "ffmpeg", "-y",
                "-i", str(segment_mp4),
                "-vf", f"fps={args.fps}",
                "-q:v", "2",
                str(frames_dir / "frame_%04d.jpg"),
            ],
            f"Extracting frames at {args.fps} fps",
        )
        existing_frames = sorted(frames_dir.glob("frame_*.jpg"))

    # 5. Probe exact duration and video resolution
    probe = run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:stream=width,height,r_frame_rate,codec_type",
            "-of", "json",
            str(segment_mp4),
        ],
        "Probing segment video properties",
    )
    probe_data = json.loads(probe.stdout)
    actual_duration = float(probe_data.get("format", {}).get("duration", duration_sec))
    v_stream = next((s for s in probe_data.get("streams", []) if s.get("codec_type") == "video"), {})

    # Map each frame index to its clip timestamp and original YouTube timestamp
    frame_index = []
    for idx, fp in enumerate(existing_frames, start=1):
        # ffmpeg fps=2 outputs center-aligned frames around (idx-0.5)/fps or (idx-1)/fps;
        # standard convention with fps filter is t = (idx - 1) / fps (first frame at ~0.0-0.25s)
        clip_t = round((idx - 1) / args.fps, 3)
        orig_t = round(start_sec + clip_t, 3)
        frame_index.append({
            "frame_num": idx,
            "filename": fp.name,
            "path": f"frames/{fp.name}",
            "clip_time": clip_t,
            "source_time": orig_t,
        })

    meta = {
        "video_url": args.url,
        "video_id": video_id,
        "video_title": video_title,
        "uploader": uploader,
        "source_start_hms": args.start,
        "source_end_hms": args.end,
        "source_start_sec": start_sec,
        "source_end_sec": end_sec,
        "segment_duration_sec": round(actual_duration, 3),
        "video_width": v_stream.get("width"),
        "video_height": v_stream.get("height"),
        "fps_extracted": args.fps,
        "num_frames": len(frame_index),
        "files": {
            "segment_mp4": "media/segment.mp4",
            "audio_wav": "media/segment.wav",
            "audio_mp3": "media/segment.mp3",
        },
        "frames": frame_index,
    }
    meta_json.write_text(json.dumps(meta, indent=2))
    print(f"[step1] Done! Duration: {actual_duration:.2f}s, Frames: {len(frame_index)}, Resolution: {meta['video_width']}x{meta['video_height']}")


if __name__ == "__main__":
    main()
