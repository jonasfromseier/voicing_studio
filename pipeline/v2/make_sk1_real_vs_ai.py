"""Build genuine Real Original (margaret1_video.mp4 gimballed+sharpened) vs Kling AI stacked MP4 and compact widget MP4s."""
import base64
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np

SCRATCH = os.path.dirname(os.path.abspath(__file__))
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"

sys.path.insert(0, SCRATCH)
from rebuild_fullneck_ai import gimbal_M


def sharpen_real(img):
    """Clean two-stage natural unsharp sharpening (zero FlashVSR+ or harsh CLAHE waxiness)."""
    gf = img.astype(np.float32)
    out = gf + 0.95 * (gf - cv2.GaussianBlur(gf, (0, 0), 1.25)) + 0.35 * (gf - cv2.GaussianBlur(gf, (0, 0), 0.6))
    return np.clip(out, 0, 255).astype(np.uint8)


def slice_wav(src_audio, t_start, dur, out_wav):
    n_samples = int(round(dur * 44100))
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{t_start:.3f}", "-t", f"{dur + 0.15:.3f}",
        "-i", src_audio,
        "-ac", "2", "-ar", "44100",
        "-af", f"apad=whole_len={n_samples},atrim=0:{dur:.6f}",
        out_wav,
    ]
    subprocess.run(cmd, check=True)


def encode_widget_clip_b64(frame_dict, f_start, f_end, fps, tag):
    avi_p = f"/tmp/w_{tag}.avi"
    mp4_p = f"/tmp/w_{tag}.mp4"
    writer = cv2.VideoWriter(avi_p, cv2.VideoWriter_fourcc(*"MJPG"), fps, (480, 216))
    for fi in range(f_start, f_end):
        crop = cv2.resize(frame_dict[fi][115:435, 110:920], (480, 216), interpolation=cv2.INTER_AREA)
        writer.write(crop)
    writer.release()
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", avi_p,
        "-c:v", "libx264", "-profile:v", "baseline", "-level", "3.0",
        "-pix_fmt", "yuv420p", "-crf", "25", "-g", "10", "-keyint_min", "10",
        "-movflags", "+faststart", "-an",
        mp4_p,
    ], check=True)
    raw = open(mp4_p, "rb").read()
    print(f"Widget MP4 {tag}: {len(raw)} bytes", flush=True)
    return "data:video/mp4;base64," + base64.b64encode(raw).decode("ascii")


def main():
    raw_js = open(REPO + "data/recordings.js", "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])
    rec = recs[1]
    clip = rec["hdClips"][0]
    bt = rec["boardTracks"]
    bt_poses = bt["p"]
    fps = float(clip["fps"])
    t0_vid = float(clip["t0"])
    orig_offset = int(round(t0_vid * fps))  # 57.0 * 25.0 = 1425

    src_orig = REPO + rec["video"]
    src_ai = REPO + clip["aiSrc"].split("?")[0]
    mix_path = REPO + rec["audio"]["mix"]
    gtr_path = REPO + rec["audio"]["guitar"]

    # Read precomputed MP3 URIs + solver predictions from sk1_audio_audit.html
    audit_html = open(os.path.join(ART, "sk1_audio_audit.html"), "r", encoding="utf-8").read()
    m = re.search(r"const AUDIT_DATA = (\{.*?\});\n", audit_html, flags=re.S)
    assert m, "Could not locate AUDIT_DATA in sk1_audio_audit.html"
    audit_data = json.loads(m.group(1))
    beats = audit_data["beats"]

    cap_orig = cv2.VideoCapture(src_orig)
    cap_ai = cv2.VideoCapture(src_ai)

    frames_real = {}
    frames_ai = {}
    for f_start, f_end in [(25, 90), (255, 350)]:
        cap_ai.set(cv2.CAP_PROP_POS_FRAMES, f_start)
        cap_orig.set(cv2.CAP_PROP_POS_FRAMES, orig_offset + f_start)
        for fi in range(f_start, f_end):
            idx_orig = orig_offset + fi
            ok_o, fr_o = cap_orig.read()
            ok_a, fr_a = cap_ai.read()
            assert ok_o and ok_a, f"Missing frame fi={fi} (orig={idx_orig})"
            pose = bt_poses[idx_orig]
            assert pose is not None and len(pose) >= 8
            M_gim = gimbal_M(pose[:8], 960, 540)
            warped = cv2.warpAffine(
                fr_o, M_gim, (960, 540),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(14, 16, 20),
            )
            frames_real[fi] = sharpen_real(warped)
            frames_ai[fi] = fr_a
    cap_orig.release()
    cap_ai.release()

    # 1) Encode 4 compact widget MP4 clips and inject into sk1_audio_widget.html
    audit_data["clips"]["m25"]["vidReal"] = encode_widget_clip_b64(frames_real, 25, 90, fps, "m25_real")
    audit_data["clips"]["m25"]["vidAi"] = encode_widget_clip_b64(frames_ai, 25, 90, fps, "m25_ai")
    audit_data["clips"]["m2627"]["vidReal"] = encode_widget_clip_b64(frames_real, 255, 350, fps, "m2627_real")
    audit_data["clips"]["m2627"]["vidAi"] = encode_widget_clip_b64(frames_ai, 255, 350, fps, "m2627_ai")

    for b in beats:
        b["tFrame"] = round(t0_vid + int(b["fi"]) / fps, 3)
        b.pop("imgB64", None)
        b.pop("realImgB64", None)

    widget_p = os.path.join(ART, "sk1_audio_widget.html")
    widget_html = open(widget_p, "r", encoding="utf-8").read()
    placeholder = "__AUDIT_DATA_PLACEHOLDER__"
    assert placeholder in widget_html, "Missing placeholder in sk1_audio_widget.html"
    json_str = json.dumps(audit_data, separators=(",", ":")).replace("</", "<\\/")
    widget_out = widget_html.replace(placeholder, json_str, 1)
    assert placeholder not in widget_out
    open(widget_p, "w", encoding="utf-8").write(widget_out)
    print(f"Updated {widget_p} ({os.path.getsize(widget_p)} bytes)", flush=True)

    js_m = re.findall(r"<script(?![^>]*src=)[^>]*>([\s\S]*?)</script>", widget_out)
    assert len(js_m) == 1
    open("/tmp/widget_inline.js", "w", encoding="utf-8").write(js_m[0])

    # 2) Build exact sample-aligned 12.80s stacked Real (Original) TOP vs Kling AI BOTTOM MP4
    slice_wav(mix_path, 58.00, 2.60, "/tmp/rva2_m25_mix.wav")
    slice_wav(mix_path, 67.20, 3.80, "/tmp/rva2_m26_mix.wav")
    slice_wav(gtr_path, 58.00, 2.60, "/tmp/rva2_m25_gtr.wav")
    slice_wav(gtr_path, 67.20, 3.80, "/tmp/rva2_m26_gtr.wav")
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", "/tmp/rva2_m25_mix.wav", "-i", "/tmp/rva2_m26_mix.wav",
        "-i", "/tmp/rva2_m25_gtr.wav", "-i", "/tmp/rva2_m26_gtr.wav",
        "-filter_complex", "[0:a][1:a][2:a][3:a]concat=n=4:v=0:a=1[aout]",
        "-map", "[aout]", "/tmp/rva2_listen_all.wav",
    ], check=True)

    raw_avi = "/tmp/rva2_video.avi"
    writer = cv2.VideoWriter(raw_avi, cv2.VideoWriter_fourcc(*"MJPG"), fps, (960, 736))
    segments = [
        ("PASS 1/2: FULL MIX (margaret1_mix.mp3)", 25, 90, "M25", (245, 220, 95)),
        ("PASS 1/2: FULL MIX (margaret1_mix.mp3)", 255, 350, "M26-M27", (245, 220, 95)),
        ("PASS 2/2: DEMUCS GUITAR STEM (margaret1_guitar.mp3)", 25, 90, "M25", (120, 255, 175)),
        ("PASS 2/2: DEMUCS GUITAR STEM (margaret1_guitar.mp3)", 255, 350, "M26-M27", (120, 255, 175)),
    ]

    for pass_lbl, f_start, f_end, seg_lbl, accent_bgr in segments:
        for fi in range(f_start, f_end):
            t_cur = t0_vid + fi / fps
            hit = None
            for b in beats:
                if b["t0"] <= t_cur <= b["t1"]:
                    hit = b
                    break

            hdr = np.full((56, 960, 3), (16, 18, 24), np.uint8)
            cv2.line(hdr, (0, 55), (960, 55), (65, 72, 85), 1)
            cv2.putText(
                hdr, f"{pass_lbl}  |  {seg_lbl}  t={t_cur:.2f}s (f={fi})",
                (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, accent_bgr, 1, cv2.LINE_AA
            )
            if hit is not None:
                top_v = hit["visOnly"]["top4"][0]
                beat_msg = f">> BEAT: {hit['name']} (f={hit['fi']})  |  Vis-Only #1: {top_v['name']} {top_v['tab']} ({round(top_v['pr']*100)}%)"
                cv2.putText(hdr, beat_msg, (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (80, 245, 255), 1, cv2.LINE_AA)
            else:
                cv2.putText(
                    hdr, "Skinner MSR (Key of A) - Real Original (TOP) vs Kling AI (BOTTOM)",
                    (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (175, 185, 200), 1, cv2.LINE_AA
                )

            top_pan = frames_real[fi][105:445, 0:960].copy()
            bot_pan = frames_ai[fi][105:445, 0:960].copy()

            cv2.rectangle(top_pan, (8, 8), (382, 30), (14, 16, 22), -1)
            cv2.putText(top_pan, "REAL ORIGINAL (Non-AI) - Gimballed + Sharpened", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 245, 190), 1, cv2.LINE_AA)
            cv2.line(top_pan, (0, 339), (960, 339), (75, 82, 95), 2)

            cv2.rectangle(bot_pan, (8, 8), (112, 30), (14, 16, 22), -1)
            cv2.putText(bot_pan, "KLING AI", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 210, 110), 1, cv2.LINE_AA)

            canvas = np.vstack([hdr, top_pan, bot_pan])
            assert canvas.shape == (736, 960, 3)
            writer.write(canvas)
    writer.release()

    out_mp4 = os.path.join(ART, "sk1_m25_m27_real_vs_ai.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", raw_avi, "-i", "/tmp/rva2_listen_all.wav",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-shortest",
        out_mp4,
    ], check=True)
    print(f"Saved {out_mp4} ({os.path.getsize(out_mp4)} bytes)", flush=True)


if __name__ == "__main__":
    main()
