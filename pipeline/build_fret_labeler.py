#!/usr/bin/env python3
import base64, json
from pathlib import Path
FR = Path("/home/antigravity/lab_m1_30s/label_frames")
ART = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce")
frames = []
for p in sorted(FR.glob("f_*.jpg")):
    t = float(p.stem[2:])
    frames.append({"t": t, "w": 626, "h": 480, "src": "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()})
html = Path("/home/antigravity/pipeline/fret_labeler_template.html").read_text().replace("__FRAMES__", json.dumps(frames)).replace("__PREFILL__", Path("/home/antigravity/lab_m1_30s/label_prefill.json").read_text())
out = ART / "fret_labeler.html"
out.write_text(html)
print(out, out.stat().st_size)
