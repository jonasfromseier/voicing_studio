"""Create sk1_m25_m27_listen.mp4 synced HD video + Mix/Guitar Stem audio & inject AUDIT_DATA into sk1_audio_widget.html."""
import json
import os
import re
import subprocess
import cv2
import numpy as np

ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"

# 1) Reuse exact precomputed AUDIT_DATA JSON from sk1_audio_audit.html into sk1_audio_widget.html
audit_html = open(os.path.join(ART, "sk1_audio_audit.html"), "r", encoding="utf-8").read()
m = re.search(r"const AUDIT_DATA = (\{.*?\});\n", audit_html, flags=re.S)
assert m, "Could not locate AUDIT_DATA JSON in sk1_audio_audit.html"
audit_json_str = m.group(1)
audit_data = json.loads(audit_json_str)

widget_p = os.path.join(ART, "sk1_audio_widget.html")
widget_html = open(widget_p, "r", encoding="utf-8").read()
assert "__AUDIT_DATA_PLACEHOLDER__" in widget_html
widget_html = widget_html.replace("__AUDIT_DATA_PLACEHOLDER__", audit_json_str, 1)
open(widget_p, "w", encoding="utf-8").write(widget_html)
print(f"Updated {widget_p} ({os.path.getsize(widget_p)} bytes)", flush=True)

# Extract inline JS from sk1_audio_widget.html for node --check validation
js_m = re.findall(r"<script(?![^>]*src=)[^>]*>([\s\S]*?)</script>", widget_html)
assert len(js_m) == 1
open("/tmp/widget_inline.js", "w", encoding="utf-8").write(js_m[0])

# 2) Build synced H.264 + AAC video clip: Part 1 (M25) + Part 2 (M26-M27) under Full Mix, then Guitar Stem
raw_js = open(REPO + "data/recordings.js").read()
recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])
rec = recs[1]
clip = rec["hdClips"][0]
fps = float(clip["fps"])
t0_vid = float(clip["t0"])
vid_path = REPO + clip["aiSrc"].split("?")[0]
mix_path = REPO + rec["audio"]["mix"]
gtr_path = REPO + rec["audio"]["guitar"]

beats = audit_data["beats"]  # exact beat windows & Vision-Only #1 predictions

def slice_wav(src_audio, t_start, dur, out_wav):
    # Exact sample duration padded/trimmed so concatenation has zero encoder frame drift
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

slice_wav(mix_path, 58.00, 2.60, "/tmp/l_m25_mix.wav")
slice_wav(mix_path, 67.20, 3.80, "/tmp/l_m26_mix.wav")
slice_wav(gtr_path, 58.00, 2.60, "/tmp/l_m25_gtr.wav")
slice_wav(gtr_path, 67.20, 3.80, "/tmp/l_m26_gtr.wav")

subprocess.run([
    "ffmpeg", "-y", "-v", "error",
    "-i", "/tmp/l_m25_mix.wav", "-i", "/tmp/l_m26_mix.wav",
    "-i", "/tmp/l_m25_gtr.wav", "-i", "/tmp/l_m26_gtr.wav",
    "-filter_complex", "[0:a][1:a][2:a][3:a]concat=n=4:v=0:a=1[aout]",
    "-map", "[aout]", "/tmp/listen_all.wav",
], check=True)

cap = cv2.VideoCapture(vid_path)
segments = [
    ("PASS 1/2: FULL MIX (margaret1_mix.mp3)", 25, 90, "M25", (245, 220, 95)),
    ("PASS 1/2: FULL MIX (margaret1_mix.mp3)", 255, 350, "M26-M27", (245, 220, 95)),
    ("PASS 2/2: DEMUCS GUITAR STEM (margaret1_guitar.mp3)", 25, 90, "M25", (120, 255, 175)),
    ("PASS 2/2: DEMUCS GUITAR STEM (margaret1_guitar.mp3)", 255, 350, "M26-M27", (120, 255, 175)),
]

# Preload exact source frames 25..90 and 255..350 cleanly
cache_frames = {}
for f_start, f_end in [(25, 90), (255, 350)]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    for fi in range(f_start, f_end):
        ok, fr = cap.read()
        assert ok, f"Missing frame {fi}"
        cache_frames[fi] = fr
cap.release()

fourcc = cv2.VideoWriter_fourcc(*"MJPG")
raw_avi = "/tmp/listen_video.avi"
out = cv2.VideoWriter(raw_avi, fourcc, fps, (960, 540))

for pass_lbl, f_start, f_end, seg_lbl, accent_bgr in segments:
    for fi in range(f_start, f_end):
        fr = cache_frames[fi].copy()
        t_cur = t0_vid + fi / fps
        hit = None
        for b in beats:
            if b["t0"] <= t_cur <= b["t1"]:
                hit = b
                break
        cv2.rectangle(fr, (0, 0), (960, 58), (16, 18, 24), -1)
        cv2.line(fr, (0, 58), (960, 58), (65, 72, 85), 1)
        cv2.putText(
            fr, f"{pass_lbl}  |  {seg_lbl}  t={t_cur:.2f}s (f={fi})",
            (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, accent_bgr, 1, cv2.LINE_AA
        )
        if hit is not None:
            top_v = hit["visOnly"]["top4"][0]
            beat_msg = f">> BEAT: {hit['name']} (f={hit['fi']})  |  Vis-Only #1: {top_v['name']} {top_v['tab']} ({round(top_v['pr']*100)}%)"
            cv2.putText(fr, beat_msg, (14, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (80, 245, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(
                fr, "Skinner MSR (Key of A) - listen to bass + chord voicings",
                (14, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (175, 185, 200), 1, cv2.LINE_AA
            )
        out.write(fr)
out.release()

out_mp4 = os.path.join(ART, "sk1_m25_m27_listen.mp4")
subprocess.run([
    "ffmpeg", "-y", "-v", "error",
    "-i", raw_avi, "-i", "/tmp/listen_all.wav",
    "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-shortest",
    out_mp4,
], check=True)
print(f"Saved {out_mp4} ({os.path.getsize(out_mp4)} bytes)", flush=True)
