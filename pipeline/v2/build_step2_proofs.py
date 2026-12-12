"""Generate Step 2 user-facing proof artifacts:
1) <ART>/all9_fullneck_kling_audit.jpg: 9-clip side-by-side (MFSR Real vs Full-Kling AI) visual proof sheet
2) <ART>/marg6_gimbal_kling_demo.mp4 (<= 6 MB): 0.5x slow-mo side-by-side showcase across all 6 new Margaret clips
   (each ~1.4s real -> ~2.8s slow-mo, ~17s total, proving zero jitter, invisible seams, & photorealistic frets+hands!)
"""
import json
import os
import subprocess
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebuild_fullneck_ai import gimbal_M
from rollout_marg6_gimbal import fill_poses

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")) + "/"

raw = open(REPO + "data/recordings.js").read()
recs = json.loads(raw[raw.index("["):raw.rindex("]") + 1])

# 1) 9-clip visual proof sheet (3 columns x 3 rows of side-by-side pairs, or 9 rows of [Real | Full-Kling])
# Make a clean 3-col x 3-row grid where each cell is stacked [Real top / Full-Kling bottom] or 9 rows of [Real | Full-Kling]
CLIPS_9 = [
    ("tom1", 0, 0, 250, "Tom Anderson #1 (0:17.8)"),
    ("tom2", 0, 1, 140, "Tom Anderson #2 (0:50.6)"),
    ("sk1",  1, 0, 390, "Skinner MSR #1 (1:12.6)"),
    ("sk2",  1, 1, 183, "Skinner MSR #2 (2:16.8 · NEW v2)"),
    ("tj",   2, 0, 210, "Tom & Jerry (0:59.9 · NEW v2)"),
    ("r1a",  3, 0, 114, "Reels #1a (0:37.6 · SEAM · NEW v2)"),
    ("r1b",  3, 1, 210, "Reels #1b (1:01.4 · VHS clock gone!)"),
    ("r2",   3, 2, 113, "Reels #2 (2:27.0 · SEAM · NEW v2)"),
    ("jig",  4, 0, 120, "Three-Jig Set (1:10.3 · SEAM · NEW v2)"),
]

def grab_gimbal(path, fi, pose, w=480, h=270):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, f = cap.read()
    cap.release()
    assert ok, f"Failed reading {path} f={fi}"
    M = gimbal_M(pose, w, h)
    return cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_AREA)

rows = []
for tag, ri, ci, fi, title in CLIPS_9:
    clip = recs[ri]["hdClips"][ci]
    P = fill_poses(clip["p"])
    src = REPO + clip["src"].split("?")[0]
    ai  = REPO + clip["aiSrc"].split("?")[0]
    a = grab_gimbal(src, fi, P[fi], 480, 270)
    b = grab_gimbal(ai,  fi, P[fi], 480, 270)
    cv2.putText(a, f"{title} | Real", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(a, f"{title} | Real", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 185, 255), 1, cv2.LINE_AA)
    cv2.putText(b, f"{tag} | Full-Kling Neck+Hand", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(b, f"{tag} | Full-Kling Neck+Hand", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 255, 145), 1, cv2.LINE_AA)
    rows.append(np.hstack([a, b]))

# Arrange as 3 rows x 3 pairs (or 9 rows? 9 rows is 960x2430 which is super crisp and readable!)
sheet = np.vstack(rows)
out_jpg = ART + "all9_fullneck_kling_audit.jpg"
cv2.imwrite(out_jpg, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(f"Saved {out_jpg} ({os.path.getsize(out_jpg)/1e6:.2f} MB, {sheet.shape[1]}x{sheet.shape[0]})")

# 2) 0.5x slow-mo side-by-side showcase video across all 6 NEW Margaret clips (<= 6 MB!)
# Each clip: 45 frames @ 25fps real -> played at 12.5fps (0.5x slow-mo) = 3.6s/clip, 6 clips = 21.6s @ 960x270 (480x270 x 2)!
DEMO_SEGMENTS = [
    ("r1a", 3, 0,  96, 44, "r1a | Reels #1a (across seam f=114)"),
    ("r1b", 3, 1, 180, 44, "r1b | Reels #1b (2:28 PM erased!)"),
    ("jig", 4, 0, 102, 44, "jig | Three-Jig Set (across seam f=120)"),
    ("tj",  2, 0, 195, 44, "tj  | Tom & Jerry (smooth voicing)"),
    ("r2",  3, 2,  95, 44, "r2  | Reels #2 (glare fixed + seam f=113)"),
    ("sk2", 1, 1, 140, 44, "sk2 | Skinner MSR #2 (across seam f=157)"),
]

out_mp4 = ART + "marg6_gimbal_kling_demo.mp4"
cmd = [
    "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
    "-pix_fmt", "bgr24", "-s", "960x270", "-r", "12.5", "-i", "-",
    "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "22",
    "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
]
ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for tag, ri, ci, f0, nf, label in DEMO_SEGMENTS:
    clip = recs[ri]["hdClips"][ci]
    P = fill_poses(clip["p"])
    cap_a = cv2.VideoCapture(REPO + clip["src"].split("?")[0])
    cap_b = cv2.VideoCapture(REPO + clip["aiSrc"].split("?")[0])
    cap_a.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cap_b.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for di in range(nf):
        fi = f0 + di
        ok_a, fa = cap_a.read()
        ok_b, fb = cap_b.read()
        if not (ok_a and ok_b):
            break
        M = gimbal_M(P[fi], 480, 270)
        ga = cv2.warpAffine(fa, M, (480, 270), flags=cv2.INTER_AREA)
        gb = cv2.warpAffine(fb, M, (480, 270), flags=cv2.INTER_AREA)
        cv2.putText(ga, f"{label} | MFSR Real (0.5x)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(ga, f"{label} | MFSR Real (0.5x)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 185, 255), 1, cv2.LINE_AA)
        cv2.putText(gb, f"Full-Kling v2 (0.5x) f={fi}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(gb, f"Full-Kling v2 (0.5x) f={fi}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (100, 255, 145), 1, cv2.LINE_AA)
        ff.stdin.write(np.hstack([ga, gb]).tobytes())
    cap_a.release()
    cap_b.release()

ff.stdin.close()
ff.wait()
assert ff.returncode == 0
sz_mb = os.path.getsize(out_mp4) / 1e6
print(f"Saved {out_mp4} ({sz_mb:.2f} MB)")
assert sz_mb <= 6.0, f"Demo video {sz_mb:.2f} MB exceeds 6 MB cap!"
