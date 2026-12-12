"""Recover highlights on a raw crop, then FlashVSR+ it (same settings as production). Output to /tmp only."""
import sys, os, subprocess, time, urllib.request, cv2, numpy as np, fal_client
sys.path.insert(0, os.path.dirname(__file__))
from hl_recover import recover3, temporal_blue

tag = sys.argv[1]
kw = dict(gain=2.0, crease=0.7)
src = f"/tmp/raw25_{tag}.mp4"; rec = f"/tmp/rec_{tag}.mp4"; out = f"/tmp/fvsr_rec_{tag}.mp4"
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS)
w, h = int(cap.get(3)), int(cap.get(4))
vw = cv2.VideoWriter(rec + ".avi", cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
for i, f in enumerate(frames):
    vw.write(recover3(f, temporal_blue(frames, i), **kw))
vw.release()
subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", rec + ".avi", "-c:v", "libx264", "-crf", "10",
                       "-preset", "slow", "-pix_fmt", "yuv420p", rec]); os.remove(rec + ".avi")
t = time.time()
url = fal_client.upload_file(rec)
res = fal_client.subscribe("openimaginglab/flashvsr-plus", arguments={
    "video_url": url, "upscale_factor": 4, "model": "base", "temporal_compression": 2, "color_fix": True,
    "video_output_type": "X264 (.mp4)", "video_quality": "high", "video_write_mode": "balanced",
    "preserve_audio": False}, with_logs=False)
dl = f"/tmp/fvsr_rec_{tag}.dl.mp4"
urllib.request.urlretrieve(res["video"]["url"], dl)
g = str(int(round(fps)))
subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", dl, "-vf", "crop=960:540:0:0", "-an", "-c:v", "libx264",
                       "-preset", "slow", "-crf", "21", "-g", g, "-keyint_min", g, "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", out]); os.remove(dl)
print(tag, "done", out, f"{time.time()-t:.0f}s", os.path.getsize(out) / 1e6, "MB")
