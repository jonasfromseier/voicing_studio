import os
import json, sys, urllib.request, fal_client
src = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "media/margaret1_hd_w1.mp4")
P = [  # (frame, x, y, label) in 960x540 HD coords
    (0, 495, 450, 1), (0, 420, 285, 1), (0, 450, 225, 1), (0, 150, 420, 0), (0, 700, 150, 0),
    (150, 570, 420, 1), (150, 450, 278, 1), (150, 480, 180, 1), (150, 250, 420, 0),
    (300, 330, 450, 1), (300, 255, 345, 1), (300, 600, 230, 0),
    (450, 540, 450, 1), (450, 450, 270, 1), (450, 250, 430, 0),
    (600, 390, 450, 1), (600, 360, 285, 1), (600, 650, 200, 0),
    (690, 660, 375, 1), (690, 630, 225, 1), (690, 300, 420, 0),
]
url = fal_client.upload_file(src)
res = fal_client.subscribe("fal-ai/sam2/video", arguments={
    "video_url": url,
    "prompts": [{"frame_index": f, "x": x, "y": y, "label": l} for f, x, y, l in P],
    "apply_mask": False,
}, with_logs=False)
print(json.dumps(res)[:600])
urllib.request.urlretrieve(res["video"]["url"], "/tmp/sam/sk1_sam.mp4")
print("saved")
